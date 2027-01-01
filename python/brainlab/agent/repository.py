from __future__ import annotations

import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

from brainlab.eval.tools import Tool, ToolError, ToolRunner
from brainlab.security.secrets import redact_probable_secrets, secret_spans


def _redact_preserving_line_breaks(text: str) -> str:
    for start, end in reversed(secret_spans(text)):
        line_breaks = "".join(character for character in text[start:end] if character in "\r\n")
        text = text[:start] + "[REDACTED_SECRET]" + line_breaks + text[end:]
    return text


@dataclass(frozen=True)
class RepositoryLimits:
    max_file_bytes: int = 128_000
    max_result_bytes: int = 24_000
    max_read_lines: int = 2_000
    max_list_entries: int = 250
    max_search_files: int = 2_000
    max_search_matches: int = 80
    command_timeout_seconds: int = 60


class RepositoryWorkspace:
    """Root-confined repository operations; deliberately no arbitrary shell access."""

    EXCLUDED = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".tox"}
    TEXT_SUFFIXES = {
        ".py", ".rs", ".toml", ".yaml", ".yml", ".json", ".md", ".txt", ".sh",
        ".bat", ".ps1", ".c", ".h", ".cpp", ".hpp", ".cu", ".mojo", ".html",
        ".css", ".js", ".ts", ".tsx", ".jsx", ".sql", ".ini", ".cfg", ".xml",
    }

    def __init__(
        self, root: Path | str, *, limits: RepositoryLimits | None = None,
        allow_writes: bool = False, allow_test_execution: bool = False,
        approve: Callable[[str, str], bool] | None = None,
    ) -> None:
        requested = Path(root).expanduser()
        if not requested.exists() or not requested.is_dir():
            raise ToolError(f"workspace is not an existing directory: {requested}")
        self.root = requested.resolve(strict=True)
        self.limits = limits or RepositoryLimits()
        self.allow_writes = allow_writes
        self.allow_test_execution = allow_test_execution
        self.approve = approve or (lambda _action, _detail: False)

    def _path(self, raw: str, *, must_exist: bool = False) -> Path:
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            raise ToolError("path must be a non-empty relative string")
        if Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute():
            raise ToolError("absolute paths and parent traversal are not allowed")
        rel = PurePosixPath(raw.replace("\\", "/"))
        if rel.is_absolute() or any(part == ".." for part in rel.parts):
            raise ToolError("absolute paths and parent traversal are not allowed")
        if rel.parts and rel.parts[0] in self.EXCLUDED:
            raise ToolError("repository metadata and dependency directories are inaccessible")
        candidate = self.root.joinpath(*rel.parts)
        current = self.root
        for part in rel.parts:
            current = current / part
            if current.is_symlink():
                raise ToolError("symlink traversal is not allowed")
        try:
            resolved = candidate.resolve(strict=must_exist)
        except OSError as exc:
            raise ToolError("requested repository path does not exist or cannot be resolved") from exc
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ToolError("path escapes the repository workspace") from exc
        if must_exist and not resolved.exists():
            raise ToolError("requested path does not exist")
        return resolved

    def list_files(self, path: str = ".", limit: int = 100) -> dict[str, Any]:
        if not 1 <= limit <= self.limits.max_list_entries:
            raise ToolError("invalid file-list limit")
        base = self.root if path in {"", "."} else self._path(path, must_exist=True)
        if not base.is_dir():
            raise ToolError("list_files path must be a directory")
        rows, truncated = [], False
        for current, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in self.EXCLUDED and not (Path(current) / d).is_symlink())
            for name in sorted(files):
                item = Path(current) / name
                if item.is_symlink():
                    continue
                rows.append({"path": item.relative_to(self.root).as_posix(), "kind": "file"})
                if len(rows) >= limit:
                    truncated = True
                    break
            if truncated:
                break
        return {"entries": rows, "truncated": truncated}

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None
    ) -> dict[str, Any]:
        if type(start_line) is not int or start_line < 1:
            raise ToolError("start_line must be a positive integer")
        if end_line is not None and (type(end_line) is not int or end_line < start_line):
            raise ToolError("end_line must be an integer greater than or equal to start_line")
        if end_line is not None and end_line - start_line + 1 > self.limits.max_read_lines:
            raise ToolError(f"line range exceeds the {self.limits.max_read_lines}-line limit")
        target = self._path(path, must_exist=True)
        if not target.is_file() or target.stat().st_size > self.limits.max_file_bytes:
            raise ToolError(f"file must be regular and <= {self.limits.max_file_bytes} bytes")
        try:
            raw = target.read_bytes()
            if len(raw) > self.limits.max_file_bytes:
                raise ToolError(f"file must be regular and <= {self.limits.max_file_bytes} bytes")
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("file is not valid UTF-8 text") from exc
        except OSError as exc:
            raise ToolError("file could not be read") from exc

        lines = text.splitlines(keepends=True)
        total_lines = len(lines)
        if total_lines > self.limits.max_read_lines and end_line is None:
            raise ToolError(
                f"file exceeds the {self.limits.max_read_lines}-line read limit; request a line range"
            )
        if total_lines and start_line > total_lines:
            raise ToolError(f"start_line exceeds the file's {total_lines} lines")
        actual_end = min(end_line, total_lines) if end_line is not None else total_lines
        safe_text = _redact_preserving_line_breaks(text)
        safe_lines = safe_text.splitlines(keepends=True)
        excerpt = "".join(safe_lines[start_line - 1:actual_end]) if total_lines else ""
        result = {
            "path": target.relative_to(self.root).as_posix(),
            "text": excerpt,
            "content_sha256": hashlib.sha256(safe_text.encode("utf-8")).hexdigest(),
            "line_start": start_line,
            "line_end": actual_end,
            "total_lines": total_lines,
        }
        if len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > self.limits.max_result_bytes:
            raise ToolError(
                f"file read result exceeds the {self.limits.max_result_bytes}-byte limit; request a narrower line range"
            )
        return result

    def search_text(self, query: str, path: str = ".", limit: int = 30) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ToolError("query must contain 1..500 characters")
        if not 1 <= limit <= self.limits.max_search_matches:
            raise ToolError("invalid search result limit")
        base = self.root if path in {"", "."} else self._path(path, must_exist=True)
        if not base.is_dir():
            raise ToolError("search path must be a directory")
        matches, scanned = [], 0
        needle = query.casefold()
        for current, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in self.EXCLUDED and not (Path(current) / d).is_symlink())
            for name in sorted(files):
                candidate = Path(current) / name
                if candidate.is_symlink() or candidate.suffix.lower() not in self.TEXT_SUFFIXES:
                    continue
                scanned += 1
                if scanned > self.limits.max_search_files:
                    return {"matches": matches, "files_scanned": scanned - 1, "truncated": True}
                try:
                    if candidate.stat().st_size > self.limits.max_file_bytes:
                        continue
                    lines = candidate.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                for number, line in enumerate(lines, 1):
                    if needle in line.casefold():
                        matches.append({"path": candidate.relative_to(self.root).as_posix(), "line": number, "text": redact_probable_secrets(line[:1000])})
                        if len(matches) >= limit:
                            return {"matches": matches, "files_scanned": scanned, "truncated": True}
        return {"matches": matches, "files_scanned": scanned, "truncated": False}

    def _git(self, args: list[str], *, timeout: int = 15) -> dict[str, Any]:
        env = {
            "PATH": os.environ.get("PATH", ""), "HOME": str(self.root),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_PAGER": "cat",
        }
        try:
            result = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-c", "diff.external=", *args], cwd=self.root, env=env, shell=False, check=False,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=min(timeout, self.limits.command_timeout_seconds),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ToolError(f"git inspection failed: {type(exc).__name__}") from exc
        return {"exit_code": result.returncode, "output": redact_probable_secrets((result.stdout + result.stderr)[:self.limits.max_result_bytes])}

    def git_status(self) -> dict[str, Any]:
        return self._git(["status", "--short", "--branch"])

    def git_diff(self, path: str = "") -> dict[str, Any]:
        args = ["-c", "core.pager=cat", "-c", "color.ui=false", "diff", "--no-ext-diff", "--no-color", "--"]
        if path:
            args.append(self._path(path).relative_to(self.root).as_posix())
        return self._git(args)


    def read_files(self, paths: list[str]) -> dict[str, Any]:
        """Read a bounded batch of repository files with one host-tool invocation."""
        if not isinstance(paths, list) or not 1 <= len(paths) <= 32:
            raise ToolError("read_files requires between 1 and 32 paths")
        if any(not isinstance(path, str) for path in paths):
            raise ToolError("every read_files path must be text")
        if len(set(paths)) != len(paths):
            raise ToolError("read_files paths must be unique")
        files = [self.read_file(path) for path in paths]
        total_bytes = sum(len(item["text"].encode("utf-8")) for item in files)
        result = {"files": files, "file_count": len(files), "total_bytes": total_bytes}
        if len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > self.limits.max_result_bytes:
            raise ToolError(
                f"combined read exceeds the {self.limits.max_result_bytes}-byte tool-result limit; "
                "read fewer or smaller files"
            )
        return result

    def apply_file_batch(self, edits: list[dict[str, str]]) -> dict[str, Any]:
        """Approve and apply a bounded batch of text-file replacements.

        New content is staged before any replacement. Existing files are backed up;
        if a replacement fails, already replaced files are restored best-effort.
        This is not a filesystem-wide transaction, so the caller receives an error
        if rollback itself cannot be completed.
        """
        if not self.allow_writes:
            raise ToolError("writes are disabled in this agent session")
        if not isinstance(edits, list) or not 1 <= len(edits) <= 32:
            raise ToolError("apply_file_batch requires between 1 and 32 file edits")

        prepared: list[dict[str, Any]] = []
        seen: set[str] = set()
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {"path", "content"}:
                raise ToolError("each edit requires exactly path and content")
            raw_path, content = edit["path"], edit["content"]
            if not isinstance(raw_path, str) or not isinstance(content, str):
                raise ToolError("edit path and content must be text")
            target = self._path(raw_path)
            relative = target.relative_to(self.root).as_posix()
            if relative in seen:
                raise ToolError("batch contains duplicate target paths")
            seen.add(relative)
            if target.is_dir():
                raise ToolError(f"write target is a directory: {relative}")
            payload = content.encode("utf-8")
            if len(payload) > self.limits.max_file_bytes:
                raise ToolError(f"write exceeds the configured file-size limit: {relative}")
            original = None
            original_mode = 0o644
            if target.exists():
                if not target.is_file() or target.stat().st_size > self.limits.max_file_bytes:
                    raise ToolError(f"existing target must be a bounded regular file: {relative}")
                original = target.read_bytes()
                try:
                    old_text = original.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ToolError(f"refusing to replace a non-UTF-8 file: {relative}") from exc
                original_mode = target.stat().st_mode & 0o777
            else:
                old_text = ""
            new_text = content
            diff = list(difflib.unified_diff(
                old_text.splitlines(), new_text.splitlines(),
                fromfile=f"a/{relative}", tofile=f"b/{relative}", lineterm="",
            ))
            prepared.append({
                "path": relative,
                "target": target,
                "payload": payload,
                "original": original,
                "original_mode": original_mode,
                "added_lines": sum(line.startswith("+") and not line.startswith("+++") for line in diff),
                "removed_lines": sum(line.startswith("-") and not line.startswith("---") for line in diff),
            })

        approval_detail = "; ".join(
            f"{item['path']} (+{item['added_lines']}/-{item['removed_lines']})"
            for item in prepared
        )
        if not self.approve("write_batch", approval_detail):
            raise ToolError("human approval denied the multi-file write")

        staged: dict[str, Path] = {}
        backups: dict[str, Path] = {}
        committed: list[dict[str, Any]] = []

        def stage(directory: Path, prefix: str, payload: bytes, mode: int) -> Path:
            fd, name = tempfile.mkstemp(prefix=prefix, dir=directory)
            path = Path(name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(path, mode)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            return path

        try:
            for item in prepared:
                target = item["target"]
                target.parent.mkdir(parents=True, exist_ok=True)
                parent = target.parent.resolve(strict=True)
                try:
                    parent.relative_to(self.root)
                except ValueError as exc:
                    raise ToolError("write parent escapes the repository workspace") from exc
                if parent != target.parent:
                    raise ToolError("symlinked parent directories are not allowed")
                staged[item["path"]] = stage(
                    parent, ".brain2-batch-", item["payload"],
                    item["original_mode"],
                )
                if item["original"] is not None:
                    backups[item["path"]] = stage(
                        parent, ".brain2-backup-", item["original"],
                        item["original_mode"],
                    )

            for item in prepared:
                target = item["target"]
                # Revalidate immediately before replacement to reduce path-race risk.
                checked = self._path(item["path"])
                if checked != target or target.parent.resolve(strict=True) != target.parent:
                    raise ToolError(f"target path changed during batch preparation: {item['path']}")
                os.replace(staged.pop(item["path"]), target)
                committed.append(item)

        except Exception as exc:
            rollback_errors = []
            for item in reversed(committed):
                path = item["path"]
                try:
                    if path in backups:
                        os.replace(backups.pop(path), item["target"])
                    else:
                        item["target"].unlink(missing_ok=True)
                except OSError as rollback_exc:
                    rollback_errors.append(f"{path}: {type(rollback_exc).__name__}")
            detail = f"multi-file write failed: {type(exc).__name__}"
            if rollback_errors:
                detail += "; rollback incomplete for " + ", ".join(rollback_errors)
            raise ToolError(detail) from None
        finally:
            for path in (*staged.values(), *backups.values()):
                path.unlink(missing_ok=True)

        return {
            "status": "written",
            "transaction": "staged replacements with best-effort rollback",
            "files": [
                {
                    "path": item["path"],
                    "bytes_written": len(item["payload"]),
                    "added_lines": item["added_lines"],
                    "removed_lines": item["removed_lines"],
                }
                for item in prepared
            ],
        }

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        if not self.allow_writes:
            raise ToolError("writes are disabled in this agent session")
        target = self._path(path)
        if target.is_dir():
            raise ToolError("write target must be a file")
        payload = content.encode("utf-8") if isinstance(content, str) else b""
        if len(payload) > self.limits.max_file_bytes:
            raise ToolError("write exceeds the configured file-size limit")
        relative = target.relative_to(self.root).as_posix()
        if not self.approve("write", relative):
            raise ToolError("human approval denied the repository write")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve(strict=True) != target.parent:
            raise ToolError("symlinked parent directories are not allowed")
        fd, temp_name = tempfile.mkstemp(prefix=".brain2-write-", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return {"path": relative, "bytes_written": len(payload), "status": "written"}

    def run_tests(self, target: str = "tests", timeout: int = 60) -> dict[str, Any]:
        if not self.allow_test_execution:
            raise ToolError("test execution is disabled in this agent session")
        test_path = self._path(target, must_exist=True)
        if not test_path.is_relative_to(self.root / "tests"):
            raise ToolError("only the repository tests/ directory may be executed")
        if not (test_path.is_dir() or (test_path.is_file() and test_path.name.startswith("test_") and test_path.suffix == ".py")):
            raise ToolError("target must be tests/ or a test_*.py file")
        relative = test_path.relative_to(self.root).as_posix()
        if not self.approve("run_tests", relative):
            raise ToolError("human approval denied test execution")
        env = {
            "PATH": os.environ.get("PATH", ""), "HOME": str(self.root),
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(self.root / "python"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "",
        }
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", relative], cwd=self.root, env=env,
                shell=False, check=False, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=max(1, min(int(timeout), self.limits.command_timeout_seconds)),
            )
            return {"exit_code": result.returncode, "output": redact_probable_secrets((result.stdout + result.stderr)[-self.limits.max_result_bytes:]), "timed_out": False}
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {"exit_code": None, "output": redact_probable_secrets((stdout + stderr)[-self.limits.max_result_bytes:]), "timed_out": True}


def create_repository_tool_runner(
    workspace: RepositoryWorkspace, *, max_calls: int = 12, include_test_execution: bool = True
) -> ToolRunner:
    tools = {
        "repo_list_files": Tool(lambda path=".", limit=100: workspace.list_files(path, limit), {
            "type": "object", "properties": {"path": {"type": "string", "maxLength": 512}, "limit": {"type": "integer"}},
            "required": [], "additionalProperties": False,
        }),
        "repo_read_file": Tool(
            lambda path, start_line=1, end_line=None: workspace.read_file(path, start_line, end_line), {
            "type": "object", "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 512},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["path"], "additionalProperties": False,
        }),
        "repo_search_text": Tool(lambda query, path=".", limit=30: workspace.search_text(query, path, limit), {
            "type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}, "path": {"type": "string", "maxLength": 512}, "limit": {"type": "integer"}},
            "required": ["query"], "additionalProperties": False,
        }),
        "repo_git_status": Tool(lambda: workspace.git_status(), {
            "type": "object", "properties": {}, "required": [], "additionalProperties": False,
        }),
        "repo_git_diff": Tool(lambda path="": workspace.git_diff(path), {
            "type": "object", "properties": {"path": {"type": "string", "maxLength": 512}},
            "required": [], "additionalProperties": False,
        }),
        "repo_read_files": Tool(lambda paths: workspace.read_files(paths), {
            "type": "object",
            "properties": {"paths": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 512},
                "minItems": 1, "maxItems": 32,
            }},
            "required": ["paths"], "additionalProperties": False,
        }),
        "repo_apply_file_batch": Tool(lambda edits: workspace.apply_file_batch(edits), {
            "type": "object",
            "properties": {"edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1, "maxLength": 512},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"], "additionalProperties": False,
                },
                "minItems": 1, "maxItems": 32,
            }},
            "required": ["edits"], "additionalProperties": False,
        }),
        "repo_write_file": Tool(lambda path, content: workspace.write_file(path, content), {
            "type": "object", "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 512}, "content": {"type": "string"}},
            "required": ["path", "content"], "additionalProperties": False,
        }),
        "repo_run_tests": Tool(lambda target="tests", timeout=60: workspace.run_tests(target, timeout), {
            "type": "object", "properties": {"target": {"type": "string", "maxLength": 512}, "timeout": {"type": "integer"}},
            "required": [], "additionalProperties": False,
        }),
    }
    if not include_test_execution:
        tools.pop("repo_run_tests")
    return ToolRunner(tools, max_calls=max_calls, max_call_bytes=140_000, max_result_bytes=workspace.limits.max_result_bytes)
