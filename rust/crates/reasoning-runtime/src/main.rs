use brainlab_reasoning_runtime::{verify, VerifyRequest, MAX_REQUEST_BYTES};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::time::{timeout, Duration};

const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024;

async fn read_http_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    limit: usize,
) -> std::io::Result<Vec<u8>> {
    let mut line = Vec::new();
    let bytes_read = (&mut *reader)
        .take((limit + 1) as u64)
        .read_until(b'\n', &mut line)
        .await?;
    if bytes_read == 0 || bytes_read > limit || !line.ends_with(b"\r\n") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "incomplete or oversized HTTP line",
        ));
    }
    Ok(line)
}

async fn read_http_request<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>, (u16, String)> {
    let request_line = read_http_line(reader, MAX_REQUEST_LINE_BYTES)
        .await
        .map_err(|error| (400, error.to_string()))?;
    let request_line = std::str::from_utf8(&request_line[..request_line.len() - 2])
        .map_err(|error| (400, error.to_string()))?;
    let fields = request_line.split_ascii_whitespace().collect::<Vec<_>>();
    if fields.len() != 3 || fields[2] != "HTTP/1.1" {
        return Err((400, "expected an HTTP/1.1 request line".to_string()));
    }
    if fields[0] != "POST" {
        return Err((405, "only POST is supported".to_string()));
    }
    if fields[1] != "/verify" {
        return Err((404, "endpoint not found".to_string()));
    }

    let mut header_bytes = 0;
    let mut content_length = None;
    let mut content_type_is_json = false;
    loop {
        let line = read_http_line(reader, MAX_REQUEST_LINE_BYTES)
            .await
            .map_err(|error| (400, error.to_string()))?;
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return Err((431, "HTTP headers exceed the size limit".to_string()));
        }
        if line == b"\r\n" {
            break;
        }
        let header = std::str::from_utf8(&line[..line.len() - 2])
            .map_err(|error| (400, error.to_string()))?;
        let (name, value) = header
            .split_once(':')
            .ok_or_else(|| (400, "malformed HTTP header".to_string()))?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err((400, "duplicate Content-Length header".to_string()));
            }
            content_length = Some(
                value
                    .parse::<usize>()
                    .map_err(|_| (400, "invalid Content-Length header".to_string()))?,
            );
        } else if name.eq_ignore_ascii_case("content-type") {
            content_type_is_json = value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("application/json")
            });
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err((400, "Transfer-Encoding is not supported".to_string()));
        }
    }

    let content_length =
        content_length.ok_or_else(|| (411, "Content-Length is required".to_string()))?;
    if content_length > MAX_REQUEST_BYTES {
        return Err((413, "request body exceeds the size limit".to_string()));
    }
    if !content_type_is_json {
        return Err((415, "Content-Type must be application/json".to_string()));
    }
    let mut body = vec![0; content_length];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|error| (400, format!("incomplete HTTP body: {error}")))?;
    Ok(body)
}

async fn respond(stream: TcpStream) -> std::io::Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let (status, response) = match read_http_request(&mut reader).await {
        Ok(body) => match serde_json::from_slice::<VerifyRequest>(&body) {
            Ok(request) => match verify(request) {
                Ok(result) => (
                    200,
                    serde_json::to_value(result)
                        .unwrap_or_else(|_| json!({"error": "serialization failed"})),
                ),
                Err(error) => (400, json!({"error": error})),
            },
            Err(error) => (400, json!({"error": format!("invalid request: {error}")})),
        },
        Err((status, error)) => (status, json!({"error": error})),
    };
    let mut body = serde_json::to_vec(&response)?;
    let status = if body.len() > MAX_REQUEST_BYTES {
        body = serde_json::to_vec(&json!({"error": "response exceeds the size limit"}))?;
        500
    } else {
        status
    };
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    };
    let headers = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    write_half.write_all(headers.as_bytes()).await?;
    write_half.write_all(&body).await?;
    write_half.shutdown().await
}

async fn serve(address: SocketAddr) -> std::io::Result<()> {
    if !address.ip().is_loopback() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "reasoning verifier binds only to a loopback address",
        ));
    }
    let listener = TcpListener::bind(address).await?;
    let permits = Arc::new(Semaphore::new(32));
    println!("reasoning verifier listening on {}", listener.local_addr()?);
    loop {
        let (stream, _) = listener.accept().await?;
        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
            drop(stream);
            continue;
        };
        tokio::spawn(async move {
            let _permit = permit;
            match timeout(Duration::from_secs(5), respond(stream)).await {
                Ok(Err(error)) => eprintln!("verifier connection error: {error}"),
                Err(_) => eprintln!("verifier connection timed out"),
                Ok(Ok(())) => {}
            }
        });
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let address = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:8787".to_string())
        .parse::<SocketAddr>()?;
    serve(address).await?;
    Ok(())
}
