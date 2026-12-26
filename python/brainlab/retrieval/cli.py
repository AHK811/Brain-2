from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from brainlab.retrieval import Document, RAGIndex, format_context


EXCLUDED = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".tox", "dist", "build"}
DEFAULT_SUFFIXES = {".py", ".rs", ".toml", ".yaml", ".yml", ".json", ".md", ".txt", ".sh",
                    ".c", ".h", ".cpp", ".hpp", ".js", ".ts", ".tsx", ".jsx", ".sql", ".ps1", ".xml"}

# Conservative high-confidence patterns. This is a safety filter, not a complete
# secret scanner; run a dedicated scanner before indexing or publishing a repo.
_SECRET_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    r"\\bAKIA[0-9A-Z]{16}\\b",
    r"\\b(?:gh[pousr]_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]{30,})\\b",
    r"\\bAIza[0-9A-Za-z_-]{30,}\\b",
    r"\\bsk_live_[0-9A-Za-z]{16,}\\b",
    r"\\bxox[baprs]-[0-9A-Za-z-]{20,}\\b",
    r"(?i)\\b(?:api[_-]?key|client[_-]?secret|access[_-]?token|password|private[_-]?key)\\b\\s*[:=]\\s*[\"']?[A-Za-z0-9_+/=-]{20,}",
))
_PLACEHOLDER = re.compile(r"(?i)\\b(?:example|placeholder|changeme|your[_-]?(?:key|token|secret)|redacted|dummy)\\b")


def contains_probable_secret(text: str) -> bool:
    """Return true for high-confidence credential patterns, without returning matches."""
    if not isinstance(text, str):
        raise TypeError("secret scan input must be text")
    for pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            if not _PLACEHOLDER.search(match.group(0)):
                return True
    return False



def _revision(root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, shell=False, check=True,
            capture_output=True, text=True, timeout=5,
            env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"},
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def index_workspace(root: Path, database: Path, *, max_file_bytes: int = 128_000) -> dict[str, object]:
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir() or max_file_bytes < 1:
        raise ValueError("root must be a directory and file-size limit positive")
    revision = _revision(root)
    index = RAGIndex(database)
    documents, skipped, skipped_secret = [], 0, 0
    indexed_total = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(name for name in dirs if name not in EXCLUDED and not (current_path / name).is_symlink())
        for name in sorted(files):
            path = current_path / name
            if path.is_symlink() or path.suffix.lower() not in DEFAULT_SUFFIXES:
                skipped += 1
                continue
            try:
                if path.stat().st_size > max_file_bytes:
                    skipped += 1
                    continue
                raw = path.read_bytes()
                text = raw.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                skipped += 1
                continue
            if not text.strip():
                continue
            if contains_probable_secret(text):
                skipped_secret += 1
                continue
            relative = path.relative_to(root).as_posix()
            documents.append(Document(
                text=text,
                source=relative,
                metadata={
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "revision": revision,
                    "indexed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "extension": path.suffix.lower(),
                },
            ))
            # Flush bounded batches: avoid retaining thousands of large files in RAM.
            if len(documents) >= 128:
                indexed_total += index.add_documents(documents)
                documents.clear()
    indexed_total += index.add_documents(documents)
    return {"database": str(database), "revision": revision, "skipped_files": skipped,
            "skipped_secret_files": skipped_secret, "indexed_chunks": indexed_total,
            "secret_scan": "high-confidence heuristic; not comprehensive",
            "max_file_bytes": max_file_bytes}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brainlab-rag", description="Build or query a lexical/dense Brain-2 RAG index.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")
    build.add_argument("--root", type=Path, required=True)
    build.add_argument("--db", type=Path, required=True)
    build.add_argument("--max-file-bytes", type=int, default=128_000)
    query = commands.add_parser("search")
    query.add_argument("--db", type=Path, required=True)
    query.add_argument("--query", required=True)
    query.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    if args.command == "index":
        print(json.dumps(index_workspace(args.root, args.db, max_file_bytes=args.max_file_bytes), indent=2))
        return 0
    hits = RAGIndex(args.db).search(args.query, top_k=args.top_k, vector_weight=0.0)
    print(format_context(hits))
    print(json.dumps([{"source_id": h.chunk_id, "source": h.source, "score": h.score} for h in hits], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
