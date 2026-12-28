from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from brainlab.agent.sandbox import SandboxLimits, SandboxManager
from brainlab.agent.repository import RepositoryWorkspace, create_repository_tool_runner
from brainlab.eval.tools import ToolError


IMAGE = "registry.example/brain2-runner:stable@sha256:" + "a" * 64


def manager_for(tmp_path: Path, **kwargs) -> SandboxManager:
    workspace = tmp_path / "source"
    workspace.mkdir(exist_ok=True)
    return SandboxManager(
        workspace,
        image_ref=IMAGE,
        state_dir=tmp_path / "runtime",
        podman_binary="/bin/true",
        verify_rootless=False,
        **kwargs,
    )


def test_requires_digest_pinned_image(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    with pytest.raises(ToolError, match="immutable"):
        SandboxManager(
            workspace, image_ref="python:3.12", state_dir=tmp_path / "runtime",
            podman_binary="/bin/true", verify_rootless=False,
        )


def test_limits_are_bounded(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="CPU"):
        manager_for(tmp_path, limits=SandboxLimits(cpus=100))


def test_workspace_snapshot_excludes_secrets_and_dependency_dirs(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (workspace / ".env").write_text("TOKEN=do-not-copy\n", encoding="utf-8")
    (workspace / "credentials.json").write_text('{"token":"not-copied"}', encoding="utf-8")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "package.json").write_text("{}", encoding="utf-8")

    manager = manager_for(tmp_path)
    destination = tmp_path / "snapshot"
    manager._copy_workspace(workspace, destination)

    assert (destination / "src" / "main.py").read_text(encoding="utf-8") == "print('ok')\n"
    assert not (destination / ".env").exists()
    assert not (destination / "credentials.json").exists()
    assert not (destination / ".git").exists()
    assert not (destination / "node_modules").exists()


def test_workspace_snapshot_rejects_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (workspace / "escape").symlink_to(outside)
    manager = manager_for(tmp_path)
    with pytest.raises(ToolError, match="symlink"):
        manager._copy_workspace(workspace, tmp_path / "snapshot")


def test_argv_and_working_directory_validation(tmp_path: Path) -> None:
    manager = manager_for(tmp_path)
    with pytest.raises(ToolError, match="argv"):
        manager._argv([])
    with pytest.raises(ToolError, match="NUL-free"):
        manager._argv(["python\x00"])
    with pytest.raises(ToolError, match="relative path"):
        manager._cwd(type("Record", (), {"workspace": tmp_path})(), "/etc")


def test_rootless_podman_is_mandatory(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()

    def fake_run(command, **kwargs):
        assert command[-3:] == ["info", "--format", "{{.Host.Security.Rootless}}"]
        return subprocess.CompletedProcess(command, 0, "false\n", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ToolError, match="rootless"):
        SandboxManager(
            workspace, image_ref=IMAGE, state_dir=tmp_path / "runtime",
            podman_binary="/bin/true", verify_rootless=True,
        )


def test_create_uses_locked_down_podman_flags_and_collects_diff(tmp_path: Path, monkeypatch) -> None:
    manager = manager_for(tmp_path)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            return subprocess.CompletedProcess(command, 0, "b" * 64 + "\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    created = manager.create()
    assert created["status"] == "created"
    assert created["network"] == "disabled"
    command = commands[0]
    for flag in (
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--userns=keep-id",
    ):
        assert flag in command
    assert "registry.example/brain2-runner:stable@sha256:" + "a" * 64 in command

    record = manager._sandbox(created["sandbox_id"])
    (record.workspace / "new.py").write_text("print('new')\n", encoding="utf-8")
    artifacts = manager.collect_artifacts(created["sandbox_id"])
    assert artifacts["changed_files"] == 1
    assert artifacts["artifacts"][0]["path"] == "new.py"
    assert "+print('new')" in artifacts["artifacts"][0]["diff"]

    destroyed = manager.destroy(created["sandbox_id"])
    assert destroyed["status"] == "destroyed"
    assert not record.root.exists()


def test_tool_runner_exposes_typed_sandbox_operations(tmp_path: Path) -> None:
    from brainlab.agent.sandbox import create_sandbox_tool_runner

    manager = manager_for(tmp_path)
    runner = create_sandbox_tool_runner(manager)
    assert {
        "sandbox_create", "sandbox_exec", "sandbox_open_session",
        "sandbox_write_session", "sandbox_read_session",
        "sandbox_close_session", "sandbox_collect_artifacts", "sandbox_destroy",
    } == set(runner.registry)


def test_workspace_snapshot_rejects_probable_secrets(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "settings.py").write_text(
        "API_TOKEN = 'ghp_" + "A" * 36 + "'\n", encoding="utf-8"
    )
    manager = manager_for(tmp_path)
    with pytest.raises(ToolError, match="probable secret"):
        manager._copy_workspace(workspace, tmp_path / "snapshot")


def test_accepts_local_image_id(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    manager = SandboxManager(
        workspace,
        image_ref="sha256:" + "b" * 64,
        state_dir=tmp_path / "runtime",
        podman_binary="/bin/true",
        verify_rootless=False,
    )
    assert manager.image_ref == "sha256:" + "b" * 64


def test_agent_can_omit_unisolated_host_test_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    runner = create_repository_tool_runner(
        RepositoryWorkspace(workspace), include_test_execution=False
    )
    assert "repo_run_tests" not in runner.registry
    assert "repo_read_file" in runner.registry
