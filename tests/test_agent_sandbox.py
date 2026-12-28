from __future__ import annotations

import io
import os
import subprocess
import tarfile
import time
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


def _tar_archive(entries: list[tuple[str, bytes]]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, value in entries:
            info = tarfile.TarInfo(name)
            info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
    return output.getvalue()


def test_create_uses_bounded_tmpfs_and_collects_diff(tmp_path: Path, monkeypatch) -> None:
    manager = manager_for(tmp_path)
    commands = []
    container_id = "b" * 64

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            return subprocess.CompletedProcess(command, 0, container_id + "\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    class FakePipeProcess:
        def __init__(self, command, **kwargs):
            commands.append(command)
            read_fd, write_fd = os.pipe()
            os.write(write_fd, _tar_archive([("new.py", b"print('new')\n")]))
            os.close(write_fd)
            self.stdout = os.fdopen(read_fd, "rb")
            self.pid = 2_000_000_000
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", FakePipeProcess)
    created = manager.create()
    assert created["status"] == "created"
    assert created["network"] == "disabled"
    command = commands[0]
    for flag in (
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--userns=keep-id",
    ):
        assert flag in command
    tmpfs_indexes = [index for index, value in enumerate(command) if value == "--tmpfs"]
    assert len(tmpfs_indexes) == 2
    workspace_mount = command[tmpfs_indexes[1] + 1]
    assert workspace_mount.startswith("/workspace:rw,")
    assert "size=256000000" in workspace_mount
    assert "nr_inodes=20129" in workspace_mount
    assert not any(str(arg).startswith("type=bind,src=") for arg in command)
    assert "registry.example/brain2-runner:stable@sha256:" + "a" * 64 in command
    assert any(
        item[1] == "cp" and item[2].endswith("/.") and item[3] == container_id + ":/workspace/"
        for item in commands
    )
    assert any(item[1] == "cp" and item[-1] == "-" for item in commands)

    record = manager._sandbox(created["sandbox_id"])
    assert not (record.root / "workspace").exists(), "the host seed copy should be removed after copy-in"
    artifacts = manager.collect_artifacts(created["sandbox_id"])
    assert artifacts["changed_files"] == 1
    assert artifacts["artifacts"][0]["path"] == "new.py"
    assert artifacts["artifacts"][0]["status"] == "added"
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



def test_rejected_state_directory_inside_workspace_is_not_created(tmp_path: Path) -> None:
    workspace = tmp_path / "source"
    workspace.mkdir()
    nested = workspace / "sandbox-state"
    with pytest.raises(ToolError, match="outside the source workspace"):
        SandboxManager(
            workspace,
            image_ref=IMAGE,
            state_dir=nested,
            podman_binary="/bin/true",
            verify_rootless=False,
        )
    assert not nested.exists()


def test_write_session_retries_partial_pty_writes(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    manager = manager_for(tmp_path)
    session_id = "a" * 32
    read_fd, write_fd = os.pipe()
    process = subprocess.Popen(["/bin/sleep", "30"])
    session = SimpleNamespace(
        session_id=session_id,
        sandbox_id="b" * 32,
        process=process,
        master_fd=write_fd,
        opened_at=time.monotonic(),
        last_activity=time.monotonic(),
    )
    manager._sessions[session_id] = session
    captured = bytearray()

    def partial_write(fd: int, data: bytes) -> int:
        amount = min(3, len(data))
        captured.extend(data[:amount])
        return amount

    monkeypatch.setattr(os, "write", partial_write)
    result = manager.write_session(session_id, "x" * 32)
    assert result["bytes"] == 32
    assert bytes(captured) == b"x" * 32

    manager._sessions.pop(session_id, None)
    os.close(read_fd)
    os.close(write_fd)
    process.terminate()
    process.wait(timeout=3)


def test_sandbox_cwd_allows_directories_created_inside_container(tmp_path: Path) -> None:
    from types import SimpleNamespace

    manager = manager_for(tmp_path)
    record = SimpleNamespace(workspace=tmp_path / "snapshot")
    assert manager._cwd(record, "build/generated") == "/workspace/build/generated"
    with pytest.raises(ToolError, match="relative path"):
        manager._cwd(record, "../outside")



def test_artifact_archive_streams_regular_files_into_private_stage(tmp_path: Path) -> None:
    manager = manager_for(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = io.BytesIO(_tar_archive([("src/new.py", b"print('ok')\n")]))
    omitted = manager._extract_workspace_archive(archive, stage)

    assert omitted == []
    assert (stage / "src" / "new.py").read_bytes() == b"print('ok')\n"


def test_artifact_archive_rejects_oversized_sparse_file_before_reading_data(tmp_path: Path) -> None:
    manager = manager_for(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    header = tarfile.TarInfo("huge.bin")
    header.size = manager.limits.max_workspace_bytes + 1
    archive = io.BytesIO(
        header.tobuf(tarfile.USTAR_FORMAT, "utf-8", "surrogateescape") + (b"\\0" * 1024)
    )

    with pytest.raises(ToolError, match="byte limit"):
        manager._extract_workspace_archive(archive, stage)
    assert not stage.exists()


def test_artifact_archive_rejects_symlinks_and_path_traversal(tmp_path: Path) -> None:
    manager = manager_for(tmp_path)
    for name, symlink in (("link", True), ("../escape", False)):
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w") as archive:
            info = tarfile.TarInfo(name)
            if symlink:
                info.type = tarfile.SYMTYPE
                info.linkname = "../../etc/passwd"
                archive.addfile(info)
            else:
                info.size = 1
                archive.addfile(info, io.BytesIO(b"x"))
        stage = tmp_path / ("stage-" + str(len(list(tmp_path.iterdir()))))
        stage.mkdir()
        with pytest.raises(ToolError):
            manager._extract_workspace_archive(io.BytesIO(output.getvalue()), stage)
        assert not stage.exists()



def test_artifact_archive_rejects_nul_in_member_name(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    manager = manager_for(tmp_path)
    stage = tmp_path / "nul-stage"
    stage.mkdir()

    class FakeArchive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            yield SimpleNamespace(name="bad\\x00name")

    monkeypatch.setattr(tarfile, "open", lambda **kwargs: FakeArchive())
    with pytest.raises(ToolError, match="invalid path"):
        manager._extract_workspace_archive(io.BytesIO(), stage)
    assert not stage.exists()


def test_sandbox_export_file_count_and_byte_limits_are_enforced_before_staging(tmp_path: Path) -> None:
    limits = SandboxLimits(max_workspace_bytes=1_000_000, max_workspace_files=10)
    manager = manager_for(tmp_path, limits=limits)
    stage = tmp_path / "quota-stage"
    stage.mkdir()
    archive = io.BytesIO(_tar_archive([("too-big.bin", b"x" * 1_000_001)]))

    with pytest.raises(ToolError, match="byte limit"):
        manager._extract_workspace_archive(archive, stage)
    assert not stage.exists()
