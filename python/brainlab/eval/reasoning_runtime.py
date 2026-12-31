from __future__ import annotations

import ipaddress
import json
import math
import socket
from collections.abc import Sequence
from typing import Any

_MAX_MESSAGE_BYTES = 64 * 1024


def verify_completion(
    completion: str,
    expected_answer: str | None = None,
    *,
    required_phrases: Sequence[str] = (),
    forbidden_phrases: Sequence[str] = (),
    host: str = "127.0.0.1",
    port: int = 8787,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Send one bounded JSON-lines verification request to the loopback Rust service."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("host must be a loopback IP address") from exc
    if not address.is_loopback:
        raise ValueError("the reasoning verifier client only connects to loopback addresses")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer in 1..=65535")
    if not math.isfinite(timeout) or not 0 < timeout <= 5:
        raise ValueError("timeout must be finite and in (0, 5] seconds")
    if not isinstance(completion, str):
        raise ValueError("completion must be a string")
    if expected_answer is not None and not isinstance(expected_answer, str):
        raise ValueError("expected_answer must be a string or None")
    if isinstance(required_phrases, (str, bytes)) or any(
        not isinstance(phrase, str) for phrase in required_phrases
    ):
        raise ValueError("required_phrases must be a sequence of strings")
    if isinstance(forbidden_phrases, (str, bytes)) or any(
        not isinstance(phrase, str) for phrase in forbidden_phrases
    ):
        raise ValueError("forbidden_phrases must be a sequence of strings")

    request = {
        "completion": completion,
        "expected_answer": expected_answer,
        "required_phrases": list(required_phrases),
        "forbidden_phrases": list(forbidden_phrases),
    }
    encoded = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
    if len(encoded) > _MAX_MESSAGE_BYTES:
        raise ValueError("verification request exceeds the 64 KiB limit")

    chunks = bytearray()
    with socket.create_connection((str(address), port), timeout=timeout) as connection:
        connection.settimeout(timeout)
        connection.sendall(encoded)
        while len(chunks) <= _MAX_MESSAGE_BYTES:
            chunk = connection.recv(min(4096, _MAX_MESSAGE_BYTES + 1 - len(chunks)))
            if not chunk:
                break
            chunks.extend(chunk)
            if b"\n" in chunk:
                break
    if len(chunks) > _MAX_MESSAGE_BYTES or not chunks.endswith(b"\n"):
        raise RuntimeError("Rust verifier returned an oversized or unterminated response")
    try:
        response = json.loads(chunks[:-1])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Rust verifier returned invalid JSON") from exc
    if not isinstance(response, dict):
        raise RuntimeError("Rust verifier response must be a JSON object")
    if "error" in response:
        raise RuntimeError(f"Rust verifier rejected the request: {response['error']}")
    return response