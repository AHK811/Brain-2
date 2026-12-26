from __future__ import annotations

import re
from collections.abc import Iterable


_PATTERNS = tuple(re.compile(pattern) for pattern in (
    # PEM private-key blocks, including the body.
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
    r"\bAIza[0-9A-Za-z_-]{30,}\b",
    r"\bsk_live_[0-9A-Za-z]{16,}\b",
    r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b",
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    r"(?i)\b(?:api[_-]?key|client[_-]?secret|secret[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|private[_-]?key|aws_secret_access_key)\b\s*[:=]\s*[\"']?([A-Za-z0-9_./+\-=]{20,})",
))
_PLACEHOLDER = re.compile(
    r"(?i)\b(?:example|placeholder|changeme|your[_-]?(?:key|token|secret)|redacted|dummy)\b"
)


def secret_spans(text: str) -> list[tuple[int, int]]:
    """Return spans of likely secrets. Heuristic only; not a complete scanner."""
    if not isinstance(text, str):
        raise TypeError("secret scan input must be text")
    spans: list[tuple[int, int]] = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(1) if pattern.groups else match.group(0)
            if value and not _PLACEHOLDER.search(value):
                start, end = match.span(1) if pattern.groups else match.span(0)
                spans.append((start, end))
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def contains_probable_secret(text: str) -> bool:
    return bool(secret_spans(text))


def redact_probable_secrets(text: str, replacement: str = "[REDACTED_SECRET]") -> str:
    """Redact heuristic matches without returning matched secret values."""
    if not isinstance(text, str):
        raise TypeError("redaction input must be text")
    spans = secret_spans(text)
    for start, end in reversed(spans):
        text = text[:start] + replacement + text[end:]
    return text


def redact_iterable(values: Iterable[str]) -> list[str]:
    return [redact_probable_secrets(value) for value in values]
