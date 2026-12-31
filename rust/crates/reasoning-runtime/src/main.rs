use brainlab_reasoning_runtime::{verify, VerifyRequest, MAX_REQUEST_BYTES};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::time::{timeout, Duration};

async fn respond(stream: TcpStream) -> std::io::Result<()> {
    let (read_half, mut write_half) = stream.split();
    let mut reader = BufReader::new(read_half);
    let mut line = Vec::new();
    let bytes_read = reader
        .take((MAX_REQUEST_BYTES + 1) as u64)
        .read_until(b'\n', &mut line)
        .await?;
    let response = if bytes_read == 0
        || bytes_read > MAX_REQUEST_BYTES
        || line.last() != Some(&b'\n')
    {
        json!({"error": "request must be one newline-terminated JSON object within the size limit"})
    } else {
        match serde_json::from_slice::<VerifyRequest>(&line[..line.len() - 1]) {
            Ok(request) => match verify(request) {
                Ok(result) => serde_json::to_value(result)
                    .unwrap_or_else(|_| json!({"error": "serialization failed"})),
                Err(error) => json!({"error": error}),
            },
            Err(error) => json!({"error": format!("invalid request: {error}")}),
        }
    };
    let mut encoded = serde_json::to_vec(&response)?;
    if encoded.len() + 1 > MAX_REQUEST_BYTES {
        encoded = serde_json::to_vec(&json!({"error": "response exceeds the size limit"}))?;
    }
    encoded.push(b'\n');
    write_half.write_all(&encoded).await?;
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
