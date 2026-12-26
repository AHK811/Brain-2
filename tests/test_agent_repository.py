from __future__ import annotations

import json
from pathlib import Path

import pytest

from brainlab.agent.repository import RepositoryWorkspace, create_repository_tool_runner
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
    assert result["exit_code"] == 0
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
