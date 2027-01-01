from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from brainlab.agent.repository import RepositoryLimits, RepositoryWorkspace, create_repository_tool_runner
from brainlab.eval.tools import ToolError


def test_workspace_reads_files_and_hides_git_metadata(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("def secure():\n    return True\n", encoding="utf-8")
    workspace = RepositoryWorkspace(root)
    assert workspace.read_file("src/app.py")["text"].startswith("def secure")
    paths = [row["path"] for row in workspace.list_files(limit=20)["entries"]]
    assert "src/app.py" in paths
    assert not any(path.startswith(".git/") for path in paths)
    assert workspace.search_text("secure")["matches"][0]["path"] == "src/app.py"


def test_read_file_supports_bounded_line_ranges_with_content_digest(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    source = b"first\r\nsecond\r\nthird\r\n"
    (root / "example.py").write_bytes(source)
    workspace = RepositoryWorkspace(root)

    excerpt = workspace.read_file("example.py", start_line=2, end_line=3)
    assert excerpt == {
        "path": "example.py",
        "text": "second\r\nthird\r\n",
        "content_sha256": hashlib.sha256(source.decode("utf-8").encode("utf-8")).hexdigest(),
        "line_start": 2,
        "line_end": 3,
        "total_lines": 3,
    }


@pytest.mark.parametrize(
    ("start_line", "end_line"),
    [(0, 1), (2, 1), (True, 1), (1, 2001)],
)
def test_read_file_rejects_invalid_or_oversized_line_ranges(
    tmp_path: Path, start_line: int, end_line: int
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_bytes(b"one\ntwo\n")
    workspace = RepositoryWorkspace(root)
    with pytest.raises(ToolError):
        workspace.read_file("example.py", start_line=start_line, end_line=end_line)


def test_registered_read_tool_accepts_line_ranges_and_rejects_extra_arguments(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_bytes(b"one\ntwo\n")
    runner = create_repository_tool_runner(RepositoryWorkspace(root))
    call = json.dumps({
        "name": "repo_read_file",
        "arguments": {"path": "example.py", "start_line": 2, "end_line": 2},
    }).encode()
    result = json.loads(runner.dispatch(call))
    assert result["text"] == "two\n"
    assert result["line_start"] == 2 and result["line_end"] == 2
    assert len(result["content_sha256"]) == 64
    invalid = json.dumps({
        "name": "repo_read_file",
        "arguments": {"path": "example.py", "unknown": True},
    }).encode()
    with pytest.raises(ToolError):
        runner.dispatch(invalid)


def test_read_file_hash_covers_redacted_content_only(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    raw = "api_key = " + "a" * 32 + "\n"
    (root / "secret.py").write_text(raw, encoding="utf-8")
    result = RepositoryWorkspace(root).read_file("secret.py")

    assert "[REDACTED_SECRET]" in result["text"]
    assert result["content_sha256"] == hashlib.sha256(result["text"].encode("utf-8")).hexdigest()
    assert result["content_sha256"] != hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_read_file_redacts_multiline_secrets_without_shifting_line_ranges(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "keys.txt").write_bytes(
        b"before\n-----BEGIN PRIVATE KEY-----\nsecret-body\n-----END PRIVATE KEY-----\nafter\n"
    )
    workspace = RepositoryWorkspace(root)

    redacted_secret_line = workspace.read_file("keys.txt", start_line=3, end_line=3)
    final_line = workspace.read_file("keys.txt", start_line=5, end_line=5)

    assert "secret-body" not in redacted_secret_line["text"]
    assert redacted_secret_line["line_start"] == redacted_secret_line["line_end"] == 3
    assert final_line["text"] == "after\n"
    assert final_line["line_start"] == final_line["line_end"] == 5


def test_read_file_enforces_serialized_result_size_limit(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("x" * 100, encoding="utf-8")
    workspace = RepositoryWorkspace(root, limits=RepositoryLimits(max_result_bytes=80))

    with pytest.raises(ToolError, match="result exceeds"):
        workspace.read_file("example.py")


def test_workspace_rejects_parent_absolute_and_symlink_escape(tmp_path: Path) -> None:
    root, outside = tmp_path / "repo", tmp_path / "outside.txt"
    root.mkdir()
    outside.write_text("secret", encoding="utf-8")
    (root / "escape").symlink_to(outside)
    workspace = RepositoryWorkspace(root)
    with pytest.raises(ToolError):
        workspace.read_file("../outside.txt")
    with pytest.raises(ToolError):
        workspace.read_file(str(outside))
    with pytest.raises(ToolError, match="symlink"):
        workspace.read_file("escape")


def test_write_is_disabled_by_default_and_requires_approval(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    denied = RepositoryWorkspace(root, allow_writes=True, approve=lambda _a, _d: False)
    with pytest.raises(ToolError, match="approval denied"):
        denied.write_file("src/new.py", "pass\n")
    approved = RepositoryWorkspace(
        root, allow_writes=True,
        approve=lambda action, detail: action == "write" and detail == "src/new.py",
    )
    result = approved.write_file("src/new.py", "pass\n")
    assert result["status"] == "written"
    assert (root / "src" / "new.py").read_text(encoding="utf-8") == "pass\n"
    with pytest.raises(ToolError, match="disabled"):
        RepositoryWorkspace(root).write_file("src/new.py", "changed")


def test_test_execution_is_disabled_and_confined_to_tests(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "malicious.py").write_text("raise RuntimeError('must not execute')", encoding="utf-8")
    (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert 2 + 2 == 4\n", encoding="utf-8")
    with pytest.raises(ToolError, match="disabled"):
        RepositoryWorkspace(root).run_tests()
    workspace = RepositoryWorkspace(
        root, allow_test_execution=True,
        approve=lambda action, detail: action == "run_tests" and detail == "tests/test_ok.py",
    )
    result = workspace.run_tests("tests/test_ok.py")
    assert result["exit_code"] == 0, result
    with pytest.raises(ToolError, match="only the repository tests"):
        workspace.run_tests("src/malicious.py")


def test_registered_repository_tools_reject_unknown_tool(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    tools = create_repository_tool_runner(RepositoryWorkspace(root))
    call = json.dumps({"name": "repo_list_files", "arguments": {"path": ".", "limit": 10}}).encode()
    result = json.loads(tools.dispatch(call))
    assert result["entries"] == []
    with pytest.raises(ToolError, match="not registered"):
        tools.dispatch(b'{"name":"run_shell","arguments":{"command":"id"}}')


def test_batch_read_returns_multiple_redacted_files_with_one_workspace_call(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("print('a')\\n", encoding="utf-8")
    (root / "b.py").write_text("TOKEN = 'ghp_" + "A" * 36 + "'\\n", encoding="utf-8")
    workspace = RepositoryWorkspace(root)
    result = workspace.read_files(["a.py", "b.py"])
    assert result["file_count"] == 2
    assert [item["path"] for item in result["files"]] == ["a.py", "b.py"]
    assert "[REDACTED_SECRET]" in result["files"][1]["text"]
    with pytest.raises(ToolError, match="unique"):
        workspace.read_files(["a.py", "a.py"])


def test_batch_write_requires_one_approval_and_replaces_multiple_files(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("old_a = 1\\n", encoding="utf-8")
    (root / "b.py").write_text("old_b = 2\\n", encoding="utf-8")
    approved = []
    workspace = RepositoryWorkspace(
        root,
        allow_writes=True,
        approve=lambda action, detail: approved.append((action, detail)) or action == "write_batch",
    )
    result = workspace.apply_file_batch([
        {"path": "a.py", "content": "new_a = 10\\n"},
        {"path": "nested/b.py", "content": "new_b = 20\\n"},
    ])
    assert result["status"] == "written"
    assert len(result["files"]) == 2
    assert (root / "a.py").read_text(encoding="utf-8") == "new_a = 10\\n"
    assert (root / "nested" / "b.py").read_text(encoding="utf-8") == "new_b = 20\\n"
    assert len(approved) == 1 and approved[0][0] == "write_batch"
    assert "a.py" in approved[0][1] and "nested/b.py" in approved[0][1]


def test_batch_write_rejects_duplicate_paths_and_denied_approval(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    workspace = RepositoryWorkspace(root, allow_writes=True, approve=lambda _a, _d: False)
    with pytest.raises(ToolError, match="duplicate"):
        workspace.apply_file_batch([
            {"path": "same.py", "content": "one"},
            {"path": "same.py", "content": "two"},
        ])
    with pytest.raises(ToolError, match="denied"):
        workspace.apply_file_batch([{"path": "new.py", "content": "blocked"}])
    assert not (root / "new.py").exists()


def test_batch_repository_tools_are_registered_and_schema_bounded(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("value = 1\\n", encoding="utf-8")
    runner = create_repository_tool_runner(RepositoryWorkspace(root))
    read = json.dumps({"name": "repo_read_files", "arguments": {"paths": ["a.py"]}}).encode()
    assert json.loads(runner.dispatch(read))["files"][0]["path"] == "a.py"
    oversized = json.dumps({"name": "repo_read_files", "arguments": {"paths": ["../escape"]}}).encode()
    with pytest.raises(ToolError):
        runner.dispatch(oversized)
