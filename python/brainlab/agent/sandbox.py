from __future__ import annotations

import difflib
import filecmp
import errno
import os
import pty
import re
import selectors
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from brainlab.eval.tools import Tool, ToolError, ToolRunner
from brainlab.security.secrets import contains_probable_secret, redact_probable_secrets


_IMAGE_DIGEST = re.compile(r"^(?:sha256:[0-9a-f]{64}|.+@sha256:[0-9a-f]{64})$")
_CONTAINER_ID = re.compile(r"^[0-9a-f]{12,64}$")
_SAFE_ID = re.compile(r"^[0-9a-f]{32}$")
_EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", ".ssh", ".aws", ".azure",
    ".kube", ".gnupg", ".docker", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache",
}
_SENSITIVE_NAMES = {
    ".env", ".npmrc", ".pypirc", ".netrc", ".git-credentials", "credentials", "credentials.json",
    "id_rsa", "id_ed25519", "authorized_keys", "known_hosts",
}
_SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}


@dataclass(frozen=True)
class SandboxLimits:
    memory: str = "2g"
    cpus: float = 2.0
    pids: int = 128
    tmpfs_mb: int = 256
    max_exec_seconds: int = 120
    max_output_bytes: int = 32_768
    max_file_bytes: int = 8_000_000
    max_workspace_files: int = 10_000
    max_workspace_bytes: int = 256_000_000
    max_sessions: int = 2
    session_idle_seconds: int = 300
    max_session_seconds: int = 1800
    artifact_bytes: int = 64_000


@dataclass
class _Sandbox:
    sandbox_id: str
    container_id: str
    root: Path
    baseline: Path
    created_at: float


@dataclass
class _TerminalSession:
    session_id: str
    sandbox_id: str
    process: subprocess.Popen[bytes]
    master_fd: int
    opened_at: float
    last_activity: float


class SandboxManager:
    """Rootless Podman execution over an isolated copy of a host-selected workspace.

    The model can choose argv and a workspace-relative cwd, but cannot choose the
    image, mounts, runtime flags, environment inherited from the host, or network
    policy. The image must be configured by the trusted host and pinned by registry
    digest or selected by its immutable local image ID.
    """

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        image_ref: str,
        state_dir: Path | str | None = None,
        podman_binary: str = "podman",
        limits: SandboxLimits | None = None,
        verify_rootless: bool = True,
    ) -> None:
        if os.name != "posix":
            raise ToolError("sandboxed terminal currently requires a POSIX host")
        if not isinstance(image_ref, str) or not _IMAGE_DIGEST.fullmatch(image_ref):
            raise ToolError("sandbox image must be an immutable image reference ending in @sha256:<64 hex>")
        if not isinstance(podman_binary, str) or not podman_binary:
            raise ToolError("podman_binary must be a non-empty executable name")
        root = Path(workspace_root).expanduser()
        if not root.exists() or not root.is_dir():
            raise ToolError("workspace root must be an existing directory")
        self.workspace_root = root.resolve(strict=True)
        self.image_ref = image_ref
        self.podman = shutil.which(podman_binary) if os.sep not in podman_binary else podman_binary
        if not self.podman or not Path(self.podman).is_file():
            raise ToolError("Podman executable was not found")
        self.limits = limits or SandboxLimits()
        self._validate_limits(self.limits)
        requested_state = (
            Path(state_dir).expanduser()
            if state_dir else Path(tempfile.gettempdir()) / "brain2-sandboxes"
        )
        # Resolve and reject unsafe locations before mkdir: an invalid path must
        # never create a directory inside the caller's source workspace.
        if requested_state.is_symlink():
            raise ToolError("sandbox state directory cannot be a symlink")
        candidate_state = requested_state.resolve(strict=False)
        if candidate_state == self.workspace_root or self.workspace_root in candidate_state.parents:
            raise ToolError("sandbox state directory must be outside the source workspace")
        if "," in str(candidate_state) or ":" in str(candidate_state):
            raise ToolError("sandbox state path cannot contain comma or colon characters")
        try:
            candidate_state.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.state_dir = candidate_state.resolve(strict=True)
            state_stat = self.state_dir.stat()
        except OSError as exc:
            raise ToolError(f"could not prepare private sandbox state directory: {type(exc).__name__}") from None
        if self.state_dir != candidate_state or not self.state_dir.is_dir():
            raise ToolError("sandbox state directory changed during setup")
        if state_stat.st_uid != os.getuid():
            raise ToolError("sandbox state directory must be owned by the current user")
        if self.state_dir == self.workspace_root or self.workspace_root in self.state_dir.parents:
            raise ToolError("sandbox state directory must be outside the source workspace")
        self.state_dir.chmod(0o700)
        self._sandboxes: dict[str, _Sandbox] = {}
        self._sessions: dict[str, _TerminalSession] = {}
        if verify_rootless:
            self._assert_rootless()

    @staticmethod
    def _validate_limits(limits: SandboxLimits) -> None:
        if not re.fullmatch(r"[1-9][0-9]*(?:[kKmMgG])", limits.memory):
            raise ToolError("memory limit must look like 512m or 2g")
        if not 0.1 <= limits.cpus <= 32:
            raise ToolError("CPU limit must be between 0.1 and 32")
        if not 16 <= limits.pids <= 4096:
            raise ToolError("PID limit must be between 16 and 4096")
        if not 16 <= limits.tmpfs_mb <= 4096:
            raise ToolError("tmpfs limit must be between 16 and 4096 MB")
        if not 1 <= limits.max_exec_seconds <= 3600:
            raise ToolError("execution timeout must be between 1 and 3600 seconds")
        if not 1024 <= limits.max_output_bytes <= 1_000_000:
            raise ToolError("output limit must be between 1 KB and 1 MB")
        if not 1 <= limits.max_file_bytes <= 100_000_000:
            raise ToolError("file-size limit is outside supported bounds")
        if not 1 <= limits.max_workspace_files <= 100_000:
            raise ToolError("workspace file limit is outside supported bounds")
        if not 1_000_000 <= limits.max_workspace_bytes <= 2_000_000_000:
            raise ToolError("workspace byte limit is outside supported bounds")
        if not 1 <= limits.max_sessions <= 8:
            raise ToolError("session limit must be between 1 and 8")
        if not 10 <= limits.session_idle_seconds <= 3600:
            raise ToolError("session idle limit must be between 10 and 3600 seconds")
        if not limits.session_idle_seconds <= limits.max_session_seconds <= 86_400:
            raise ToolError("session lifetime must be at least its idle limit and at most one day")
        if not 1024 <= limits.artifact_bytes <= 1_000_000:
            raise ToolError("artifact limit must be between 1 KB and 1 MB")

    def _host(self, args: list[str], *, timeout: int = 20) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                [self.podman, *args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                shell=False,
                close_fds=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ToolError(f"Podman control operation failed: {type(exc).__name__}") from None
        if result.returncode != 0:
            detail = redact_probable_secrets((result.stderr or result.stdout)[:2000])
            raise ToolError(f"Podman operation failed (exit {result.returncode}): {detail}")
        return result

    def _assert_rootless(self) -> None:
        result = self._host(["info", "--format", "{{.Host.Security.Rootless}}"], timeout=20)
        if result.stdout.strip().lower() != "true":
            raise ToolError("Podman must be configured in rootless mode; refusing privileged runtime")
        cgroups = self._host(["info", "--format", "{{.Host.CgroupsVersion}}"], timeout=20)
        if cgroups.stdout.strip().lower() != "v2":
            raise ToolError("rootless Podman with cgroups v2 is required to enforce sandbox resource limits")

    @staticmethod
    def _sensitive(relative: str) -> bool:
        path = PurePosixPath(relative)
        name = path.name.lower()
        if name in _SENSITIVE_NAMES or name.startswith(".env.") and name not in {
            ".env.example", ".env.sample", ".env.template"
        }:
            return True
        if path.suffix.lower() in _SENSITIVE_SUFFIXES:
            return True
        if name.startswith(("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_xmss")):
            return True
        return False

    def _copy_workspace(self, source: Path, destination: Path) -> None:
        files = 0
        entries = 0
        total = 0
        destination.mkdir(parents=True, mode=0o700)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        entry_limit = self.limits.max_workspace_files * 2 + 128

        def visit(source_fd: int, dst: Path, relative: PurePosixPath) -> None:
            nonlocal files, entries, total
            # scandir streams entries; listdir would allocate all names before
            # the entry-count quota had a chance to run.
            with os.scandir(source_fd) as iterator:
                for entry in iterator:
                    entries += 1
                    if entries > entry_limit:
                        raise ToolError("workspace snapshot exceeded the configured entry-count limit")
                    name = entry.name
                    rel = relative / name
                    rel_text = rel.as_posix()
                    info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        raise ToolError(f"workspace snapshot rejected symlink: {rel_text}")
                    if stat.S_ISDIR(info.st_mode):
                        if name in _EXCLUDED_DIRS:
                            continue
                        child = dst / name
                        child.mkdir(mode=0o700)
                        try:
                            child_fd = os.open(name, directory_flags, dir_fd=source_fd)
                        except OSError:
                            raise ToolError(f"workspace directory changed during snapshot: {rel_text}") from None
                        try:
                            visit(child_fd, child, rel)
                        finally:
                            os.close(child_fd)
                    elif stat.S_ISREG(info.st_mode):
                        files += 1
                        if files > self.limits.max_workspace_files:
                            raise ToolError("workspace snapshot exceeded the configured file-count limit")
                        if self._sensitive(rel_text):
                            continue
                        try:
                            file_fd = os.open(name, file_flags, dir_fd=source_fd)
                        except OSError:
                            raise ToolError(f"workspace file changed during snapshot: {rel_text}") from None
                        try:
                            opened = os.fstat(file_fd)
                            if not stat.S_ISREG(opened.st_mode):
                                raise ToolError(f"workspace snapshot rejected non-regular file: {rel_text}")
                            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                                raise ToolError(f"workspace file changed during snapshot: {rel_text}")
                            if opened.st_size > self.limits.max_file_bytes:
                                continue
                            with os.fdopen(file_fd, "rb", closefd=False) as reader:
                                raw = reader.read(self.limits.max_file_bytes + 1)
                            if len(raw) > self.limits.max_file_bytes:
                                continue
                            total += len(raw)
                            if total > self.limits.max_workspace_bytes:
                                raise ToolError("workspace snapshot exceeded the configured byte limit")
                            try:
                                decoded = raw.decode("utf-8")
                            except UnicodeDecodeError:
                                decoded = None
                            if decoded is not None and contains_probable_secret(decoded):
                                raise ToolError(f"workspace snapshot rejected a probable secret in: {rel_text}")
                            target = dst / name
                            with target.open("xb") as writer:
                                writer.write(raw)
                            mode = opened.st_mode & 0o777
                            target.chmod((mode & 0o755) | 0o600)
                        finally:
                            os.close(file_fd)
                    else:
                        raise ToolError(f"workspace snapshot rejected special file: {rel_text}")

        try:
            source_fd = os.open(source, directory_flags)
            try:
                visit(source_fd, destination, PurePosixPath())
            finally:
                os.close(source_fd)
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    def _extract_workspace_archive(self, source: Any, destination: Path) -> list[str]:
        """Stream a Podman tar archive into private staging under strict quotas."""
        files = 0
        entries = 0
        total = 0
        omitted: list[str] = []
        entry_limit = self.limits.max_workspace_files * 2 + 128

        try:
            archive = tarfile.open(fileobj=source, mode="r|*")
            with archive:
                for member in archive:
                    entries += 1
                    if entries > entry_limit:
                        raise ToolError("sandbox artifact archive exceeded the configured entry-count limit")
                    if not isinstance(member.name, str) or len(member.name) > 4096 or "\x00" in member.name:
                        raise ToolError("sandbox artifact archive contains an invalid path")
                    relative = PurePosixPath(member.name)
                    if relative.is_absolute() or any(part == ".." for part in relative.parts):
                        raise ToolError("sandbox artifact archive contains a path outside /workspace")
                    parts = tuple(part for part in relative.parts if part not in {"", "."})
                    if not parts:
                        continue
                    relative_text = PurePosixPath(*parts).as_posix()
                    target = destination.joinpath(*parts)

                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True, mode=0o700)
                        continue
                    if not member.isfile():
                        raise ToolError(f"sandbox artifact archive rejected a non-regular file: {relative_text}")
                    if member.size < 0:
                        raise ToolError(f"sandbox artifact archive has an invalid size: {relative_text}")

                    files += 1
                    if files > self.limits.max_workspace_files:
                        raise ToolError("sandbox artifact archive exceeded the configured file-count limit")
                    total += member.size
                    if total > self.limits.max_workspace_bytes:
                        # Check apparent size before extraction: sparse files can
                        # have huge logical sizes while consuming little tmpfs.
                        raise ToolError("sandbox artifact archive exceeded the configured byte limit")

                    if self._sensitive(relative_text):
                        omitted.append(relative_text)
                        continue
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ToolError(f"sandbox artifact archive could not read: {relative_text}")
                    if member.size > self.limits.max_file_bytes:
                        omitted.append(relative_text)
                        continue

                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    with target.open("xb") as writer:
                        remaining = member.size
                        while remaining:
                            chunk = stream.read(min(1 << 20, remaining))
                            if not chunk:
                                raise ToolError(f"sandbox artifact archive is truncated: {relative_text}")
                            writer.write(chunk)
                            remaining -= len(chunk)
                    target.chmod((member.mode & 0o755) | 0o600)
        except ToolError:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        except (OSError, tarfile.TarError, EOFError) as exc:
            shutil.rmtree(destination, ignore_errors=True)
            raise ToolError(f"sandbox artifact archive is invalid: {type(exc).__name__}") from None
        return omitted

    def _copy_container_workspace(self, record: _Sandbox, destination: Path) -> list[str]:
        """Stream Podman's tar output; never expand sparse files on host storage."""
        try:
            process = subprocess.Popen(
                [self.podman, "cp", f"{record.container_id}:/workspace/.", "-"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                shell=False,
                close_fds=True,
                start_new_session=True,
            )
        except OSError as exc:
            raise ToolError(f"could not start Podman artifact export: {type(exc).__name__}") from None
        assert process.stdout is not None
        deadline = time.monotonic() + 300.0
        descriptor = process.stdout.fileno()

        class TimedPipeReader:
            def close(self) -> None:
                # The process pipe is owned by _copy_container_workspace's finally block.
                return None

            def read(self, size: int = -1) -> bytes:
                if size == 0:
                    return b""
                wanted = (1 << 16) if size is None or size < 0 else size
                result = bytearray()
                while len(result) < wanted:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out reading sandbox artifact archive")
                    ready, _, _ = select.select([descriptor], [], [], remaining)
                    if not ready:
                        raise TimeoutError("timed out reading sandbox artifact archive")
                    chunk = os.read(descriptor, min(1 << 16, wanted - len(result)))
                    if not chunk:
                        break
                    result.extend(chunk)
                return bytes(result)

        try:
            omitted = self._extract_workspace_archive(TimedPipeReader(), destination)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError("Podman artifact export exceeded its 300-second deadline")
            try:
                result = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                raise ToolError("Podman artifact export exceeded its 300-second deadline") from None
            if result != 0:
                raise ToolError(f"Podman artifact export failed with exit code {result}")
            return omitted
        except Exception as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            shutil.rmtree(destination, ignore_errors=True)
            if isinstance(exc, TimeoutError):
                raise ToolError("Podman artifact export exceeded its 300-second deadline") from None
            raise
        finally:
            process.stdout.close()

    def create(self) -> dict[str, Any]:
        if len(self._sandboxes) >= 16:
            raise ToolError("maximum active sandbox count reached")
        sandbox_id = uuid.uuid4().hex
        root = self.state_dir / sandbox_id
        baseline = root / "baseline"
        workspace = root / "workspace"
        root.mkdir(mode=0o700)
        try:
            self._copy_workspace(self.workspace_root, baseline)
            self._copy_workspace(self.workspace_root, workspace)
            name = "brain2-" + sandbox_id
            uid_gid = f"{os.getuid()}:{os.getgid()}"
            args = [
                "run", "--detach", "--rm", "--name", name, "--pull=never",
                "--label", "io.brain2.managed=true", "--label", "io.brain2.sandbox_id=" + sandbox_id,
                "--network=none", "--read-only", "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit", str(self.limits.pids),
                "--memory", self.limits.memory,
                "--cpus", str(self.limits.cpus),
                "--ipc=private", "--uts=private",
                "--ulimit", "nofile=1024:1024",
                "--ulimit", "core=0",
                "--tmpfs", f"/tmp:rw,nosuid,nodev,size={self.limits.tmpfs_mb}m",
                "--userns=keep-id", "--user", uid_gid,
                "--tmpfs",
                f"/workspace:rw,nosuid,nodev,size={self.limits.max_workspace_bytes},nr_inodes={self.limits.max_workspace_files * 2 + 129},mode=0700,uid={os.getuid()},gid={os.getgid()}",
                "--workdir=/workspace",
                "--env", "HOME=/tmp",
                "--env", "TMPDIR=/tmp",
                "--env", "CARGO_HOME=/tmp/cargo",
                "--env", "RUSTUP_HOME=/opt/rustup",
                "--env", "PYTHONUSERBASE=/tmp/pyuser",
                "--env", "PIP_CACHE_DIR=/tmp/pip-cache",
                "--env", "PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "--entrypoint", "/bin/sleep",
                self.image_ref, "infinity",
            ]
            result = self._host(args, timeout=60)
            container_id = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
            if not _CONTAINER_ID.fullmatch(container_id):
                raise ToolError("Podman returned an invalid container identifier")
            # /workspace is a size- and inode-bounded tmpfs inside the container,
            # never a writable host bind mount. Only this bounded seed is copied in.
            self._host(["cp", str(workspace) + "/.", f"{container_id}:/workspace/"], timeout=300)
            shutil.rmtree(workspace, ignore_errors=True)
            record = _Sandbox(sandbox_id, container_id, root, baseline, time.monotonic())
            self._sandboxes[sandbox_id] = record
        except Exception:
            # If a container was created but its ID could not be parsed, remove it by
            # the host-generated name. No user-controlled string enters this command.
            try:
                self._host(["rm", "--force", "--ignore", "brain2-" + sandbox_id], timeout=20)
            except ToolError:
                pass
            shutil.rmtree(root, ignore_errors=True)
            raise
        return {
            "sandbox_id": sandbox_id,
            "status": "created",
            "execution": "rootless Podman",
            "network": "disabled",
            "image": self.image_ref,
            "workspace_files": "copied; secrets and dependency/build directories excluded",
        }

    def _sandbox(self, sandbox_id: str) -> _Sandbox:
        if not isinstance(sandbox_id, str) or not _SAFE_ID.fullmatch(sandbox_id):
            raise ToolError("invalid sandbox identifier")
        record = self._sandboxes.get(sandbox_id)
        if record is None:
            raise ToolError("sandbox does not exist or has been destroyed")
        return record

    @staticmethod
    def _cwd(record: _Sandbox, cwd: str) -> str:
        if not isinstance(cwd, str) or not cwd or len(cwd) > 512 or "\x00" in cwd or "\\" in cwd:
            raise ToolError("cwd must be a non-empty workspace-relative POSIX path")
        relative = PurePosixPath(cwd)
        if relative.is_absolute() or any(part == ".." for part in relative.parts):
            raise ToolError("cwd must be a relative path that remains inside the sandbox workspace")
        # The live workspace is a container tmpfs, not a host path. Validate
        # lexically here; Podman checks directory existence when the command starts.
        return "/workspace" if cwd == "." else "/workspace/" + relative.as_posix()

    @staticmethod
    def _argv(argv: list[str]) -> list[str]:
        if not isinstance(argv, list) or not 1 <= len(argv) <= 64:
            raise ToolError("argv must contain between 1 and 64 arguments")
        checked = []
        total = 0
        for arg in argv:
            if not isinstance(arg, str) or "\x00" in arg or len(arg) > 4096:
                raise ToolError("each argv element must be NUL-free text of at most 4096 characters")
            total += len(arg.encode("utf-8"))
            checked.append(arg)
        if total > 16_384:
            raise ToolError("combined argv exceeds 16 KB")
        if not checked[0]:
            raise ToolError("argv[0] must not be empty")
        return checked

    def _exec_command(self, record: _Sandbox, argv: list[str], cwd: str) -> list[str]:
        return [
            "exec", "--workdir", cwd,
            "--env", "HOME=/tmp",
            "--env", "TMPDIR=/tmp",
            "--env", "CARGO_HOME=/tmp/cargo",
            "--env", "RUSTUP_HOME=/opt/rustup",
            "--env", "PYTHONUSERBASE=/tmp/pyuser",
            "--env", "PIP_CACHE_DIR=/tmp/pip-cache",
            "--env", "PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            record.container_id, *argv,
        ]

    def _stop_after_failure(self, record: _Sandbox) -> None:
        try:
            self.destroy(record.sandbox_id)
        except ToolError:
            self._sandboxes.pop(record.sandbox_id, None)
            shutil.rmtree(record.root, ignore_errors=True)

    def exec(
        self,
        sandbox_id: str,
        argv: list[str],
        *,
        cwd: str = ".",
        timeout: int = 60,
    ) -> dict[str, Any]:
        record = self._sandbox(sandbox_id)
        checked_argv = self._argv(argv)
        workdir = self._cwd(record, cwd)
        if type(timeout) is not int or not 1 <= timeout <= self.limits.max_exec_seconds:
            raise ToolError(f"timeout must be between 1 and {self.limits.max_exec_seconds} seconds")
        process = subprocess.Popen(
            [self.podman, *self._exec_command(record, checked_argv, workdir)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
        started = time.monotonic()
        deadline = started + timeout
        output = {"stdout": bytearray(), "stderr": bytearray()}
        exceeded = False
        timed_out = False
        selector = selectors.DefaultSelector()
        assert process.stdout is not None and process.stderr is not None
        for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        try:
            while True:
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                if not selector.get_map() and process.poll() is not None:
                    break
                events = selector.select(min(0.1, max(0.0, deadline - time.monotonic())))
                for key, _ in events:
                    try:
                        chunk = os.read(key.fileobj.fileno(), 8192)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    name = key.data
                    output[name].extend(chunk)
                    if len(output["stdout"]) + len(output["stderr"]) > self.limits.max_output_bytes:
                        exceeded = True
                        break
                if exceeded:
                    break
        finally:
            selector.close()
        if timed_out or exceeded:
            self._stop_after_failure(record)
            try:
                process.kill()
            except OSError:
                pass
            process.wait(timeout=5)
            elapsed = (time.monotonic() - started) * 1000
            return {
                "status": "terminated",
                "exit_code": None,
                "timed_out": timed_out,
                "output_limit_exceeded": exceeded,
                "sandbox_destroyed": True,
                "stdout": redact_probable_secrets(bytes(output["stdout"][:self.limits.max_output_bytes]).decode("utf-8", "replace")),
                "stderr": redact_probable_secrets(bytes(output["stderr"][:self.limits.max_output_bytes]).decode("utf-8", "replace")),
                "elapsed_ms": round(elapsed, 2),
            }
        try:
            exit_code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self._stop_after_failure(record)
            process.kill()
            process.wait(timeout=5)
            timed_out = True
            exit_code = None
        elapsed = (time.monotonic() - started) * 1000
        return {
            "status": "completed" if exit_code == 0 else "failed",
            "exit_code": exit_code,
            "timed_out": timed_out,
            "output_limit_exceeded": False,
            "sandbox_destroyed": timed_out,
            "stdout": redact_probable_secrets(bytes(output["stdout"]).decode("utf-8", "replace")),
            "stderr": redact_probable_secrets(bytes(output["stderr"]).decode("utf-8", "replace")),
            "elapsed_ms": round(elapsed, 2),
        }

    def open_session(self, sandbox_id: str, *, cwd: str = ".") -> dict[str, Any]:
        record = self._sandbox(sandbox_id)
        workdir = self._cwd(record, cwd)
        active = [item for item in self._sessions.values() if item.sandbox_id == sandbox_id]
        if len(active) >= self.limits.max_sessions:
            raise ToolError("maximum terminal session count reached for this sandbox")
        master, slave = pty.openpty()
        command = [
            self.podman, "exec", "--interactive", "--tty",
            "--workdir", workdir,
            "--env", "HOME=/tmp",
            "--env", "TMPDIR=/tmp",
            "--env", "CARGO_HOME=/tmp/cargo",
            "--env", "RUSTUP_HOME=/opt/rustup",
            "--env", "PYTHONUSERBASE=/tmp/pyuser",
            "--env", "PIP_CACHE_DIR=/tmp/pip-cache",
            "--env", "PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            record.container_id, "/bin/sh",
        ]
        try:
            process = subprocess.Popen(
                command,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                shell=False,
                close_fds=True,
                start_new_session=True,
            )
        except OSError as exc:
            os.close(master)
            os.close(slave)
            raise ToolError(f"could not open sandbox terminal: {type(exc).__name__}") from None
        os.close(slave)
        os.set_blocking(master, False)
        session_id = uuid.uuid4().hex
        now = time.monotonic()
        self._sessions[session_id] = _TerminalSession(
            session_id, sandbox_id, process, master, now, now
        )
        return {"session_id": session_id, "sandbox_id": sandbox_id, "status": "opened"}

    def _session(self, session_id: str) -> _TerminalSession:
        if not isinstance(session_id, str) or not _SAFE_ID.fullmatch(session_id):
            raise ToolError("invalid terminal session identifier")
        session = self._sessions.get(session_id)
        if session is None:
            raise ToolError("terminal session is not active")
        now = time.monotonic()
        expired = (
            now - session.last_activity > self.limits.session_idle_seconds
            or now - session.opened_at > self.limits.max_session_seconds
        )
        if expired or session.process.poll() is not None:
            self.close_session(session_id)
            raise ToolError("terminal session expired or process exited")
        return session

    def write_session(self, session_id: str, text: str) -> dict[str, Any]:
        session = self._session(session_id)
        if not isinstance(text, str) or not text or len(text.encode("utf-8")) > 4096:
            raise ToolError("terminal input must contain 1..4096 UTF-8 bytes")
        payload = text.encode("utf-8")
        sent = 0
        deadline = time.monotonic() + 2.0
        import select

        try:
            while sent < len(payload):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError(f"terminal input timed out after sending {sent} of {len(payload)} bytes")
                try:
                    count = os.write(session.master_fd, payload[sent:])
                    if count <= 0:
                        raise ToolError("terminal input made no forward progress")
                    sent += count
                except BlockingIOError:
                    _, writable, _ = select.select([], [session.master_fd], [], remaining)
                    if not writable:
                        raise ToolError(f"terminal input timed out after sending {sent} of {len(payload)} bytes")
        except OSError as exc:
            raise ToolError(f"terminal input failed after sending {sent} bytes: {type(exc).__name__}") from None
        session.last_activity = time.monotonic()
        return {"session_id": session_id, "status": "input_sent", "bytes": sent}

    def read_session(self, session_id: str, *, wait_ms: int = 250) -> dict[str, Any]:
        session = self._session(session_id)
        if type(wait_ms) is not int or not 0 <= wait_ms <= 5000:
            raise ToolError("wait_ms must be between 0 and 5000")
        import select

        chunks: list[bytes] = []
        remaining = 16_384
        ready, _, _ = select.select([session.master_fd], [], [], wait_ms / 1000)
        while ready and remaining > 0:
            try:
                chunk = os.read(session.master_fd, min(4096, remaining))
            except OSError as exc:
                if exc.errno in {errno.EIO, errno.EBADF}:
                    break
                raise ToolError(f"terminal read failed: {type(exc).__name__}") from None
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
            ready, _, _ = select.select([session.master_fd], [], [], 0)
        session.last_activity = time.monotonic()
        return {
            "session_id": session_id,
            "output": redact_probable_secrets(b"".join(chunks).decode("utf-8", "replace")),
            "truncated": remaining == 0,
            "process_running": session.process.poll() is None,
        }

    def close_session(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return {"session_id": session_id, "status": "already_closed"}
        try:
            os.write(session.master_fd, b"\x04")
        except OSError:
            pass
        try:
            session.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            session.process.terminate()
            try:
                session.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                session.process.kill()
                session.process.wait(timeout=2)
        try:
            os.close(session.master_fd)
        except OSError:
            pass
        return {"session_id": session_id, "status": "closed"}

    def collect_artifacts(self, sandbox_id: str) -> dict[str, Any]:
        record = self._sandbox(sandbox_id)

        def file_map(root: Path) -> dict[str, Path]:
            result: dict[str, Path] = {}
            total = 0
            visited_dirs = 0
            for current, dirs, files in os.walk(root, followlinks=False):
                base = Path(current)
                visited_dirs += 1
                if visited_dirs > self.limits.max_workspace_files + 128:
                    raise ToolError("sandbox artifact snapshot exceeded the configured directory-count limit")
                dirs[:] = [
                    name for name in dirs
                    if name not in _EXCLUDED_DIRS and not (base / name).is_symlink()
                ]
                for name in files:
                    path = base / name
                    if path.is_symlink() or not path.is_file():
                        continue
                    relative = path.relative_to(root).as_posix()
                    if self._sensitive(relative):
                        continue
                    info = path.stat(follow_symlinks=False)
                    result[relative] = path
                    total += info.st_size
                    if len(result) > self.limits.max_workspace_files:
                        raise ToolError("sandbox artifact snapshot exceeded the configured file-count limit")
                    if total > self.limits.max_workspace_bytes:
                        raise ToolError("sandbox artifact snapshot exceeded the configured byte limit")
            return result

        with tempfile.TemporaryDirectory(prefix="brain2-artifacts-", dir=self.state_dir) as temporary:
            exported = Path(temporary) / "workspace"
            exported.mkdir(mode=0o700)
            omitted_paths = set(self._copy_container_workspace(record, exported))
            before, after = file_map(record.baseline), file_map(exported)
            rows = []
            remaining = self.limits.artifact_bytes
            changed_files = 0
            for relative in sorted(set(before) | set(after)):
                old_path, new_path = before.get(relative), after.get(relative)
                if old_path is not None and new_path is not None and filecmp.cmp(old_path, new_path, shallow=False):
                    continue
                old = (
                    b"" if old_path is None else
                    old_path.read_bytes() if old_path.stat().st_size <= self.limits.max_file_bytes else None
                )
                new = (
                    b"" if new_path is None else
                    new_path.read_bytes() if new_path.stat().st_size <= self.limits.max_file_bytes else None
                )
                if old == new and old is not None:
                    continue
                changed_files += 1
                if len(rows) >= 100:
                    continue
                status = "added" if old_path is None else "deleted" if new_path is None else "modified"
                if old is None or new is None:
                    rows.append({"path": relative, "status": status, "diff": None, "note": "binary or oversized file; contents omitted"})
                    continue
                try:
                    old_text = old.decode("utf-8").splitlines()
                    new_text = new.decode("utf-8").splitlines()
                except UnicodeDecodeError:
                    rows.append({"path": relative, "status": status, "diff": None, "note": "binary file; contents omitted"})
                    continue
                if len(old) + len(new) > max(1_000_000, self.limits.artifact_bytes * 8):
                    rows.append({"path": relative, "status": status, "diff": None, "note": "file exceeds bounded diff-input budget"})
                    continue
                diff = "\n".join(difflib.unified_diff(
                    old_text, new_text, fromfile="a/" + relative, tofile="b/" + relative, lineterm=""
                ))
                encoded = redact_probable_secrets(diff).encode("utf-8")
                if len(encoded) > remaining:
                    rows.append({"path": relative, "status": status, "diff": None, "note": "artifact output budget reached"})
                    continue
                rows.append({"path": relative, "status": status, "diff": encoded.decode("utf-8")})
                remaining -= len(encoded)

            for relative in sorted(omitted_paths):
                if relative in after:
                    continue
                changed_files += 1
                if len(rows) >= 100:
                    continue
                status = "modified" if relative in before else "added"
                rows.append({
                    "path": relative,
                    "status": status,
                    "diff": None,
                    "note": "sensitive or oversized file; contents omitted",
                })
        return {
            "sandbox_id": sandbox_id,
            "changed_files": changed_files,
            "returned_files": len(rows),
            "truncated_files": max(0, changed_files - len(rows)),
            "remaining_diff_bytes": remaining,
            "artifacts": rows,
        }

    def close_all(self) -> None:
        """Best-effort teardown for normal CLI shutdown and atexit cleanup."""
        for sandbox_id in list(self._sandboxes):
            try:
                self.destroy(sandbox_id)
            except ToolError:
                self._sandboxes.pop(sandbox_id, None)

    def destroy(self, sandbox_id: str) -> dict[str, Any]:
        record = self._sandbox(sandbox_id)
        for session_id, session in list(self._sessions.items()):
            if session.sandbox_id == sandbox_id:
                self.close_session(session_id)
        try:
            self._host(["rm", "--force", "--ignore", record.container_id], timeout=30)
        finally:
            self._sandboxes.pop(sandbox_id, None)
            shutil.rmtree(record.root, ignore_errors=True)
        return {"sandbox_id": sandbox_id, "status": "destroyed"}


def create_sandbox_tool_runner(manager: SandboxManager, *, max_calls: int = 100) -> ToolRunner:
    """Build the typed agent tool registry for a trusted SandboxManager."""
    tools = {
        "sandbox_create": Tool(lambda: manager.create(), {
            "type": "object", "properties": {}, "required": [], "additionalProperties": False,
        }),
        "sandbox_exec": Tool(lambda sandbox_id, argv, cwd=".", timeout=60: manager.exec(
            sandbox_id, argv, cwd=cwd, timeout=timeout
        ), {
            "type": "object",
            "properties": {
                "sandbox_id": {"type": "string", "minLength": 32, "maxLength": 32},
                "argv": {"type": "array", "items": {"type": "string", "maxLength": 4096}, "minItems": 1, "maxItems": 64},
                "cwd": {"type": "string", "maxLength": 512},
                "timeout": {"type": "integer"},
            },
            "required": ["sandbox_id", "argv"], "additionalProperties": False,
        }),
        "sandbox_open_session": Tool(lambda sandbox_id, cwd=".": manager.open_session(
            sandbox_id, cwd=cwd
        ), {
            "type": "object",
            "properties": {
                "sandbox_id": {"type": "string", "minLength": 32, "maxLength": 32},
                "cwd": {"type": "string", "maxLength": 512},
            },
            "required": ["sandbox_id"], "additionalProperties": False,
        }),
        "sandbox_write_session": Tool(lambda session_id, text: manager.write_session(
            session_id, text
        ), {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "minLength": 32, "maxLength": 32},
                "text": {"type": "string", "minLength": 1, "maxLength": 4096},
            },
            "required": ["session_id", "text"], "additionalProperties": False,
        }),
        "sandbox_read_session": Tool(lambda session_id, wait_ms=250: manager.read_session(
            session_id, wait_ms=wait_ms
        ), {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "minLength": 32, "maxLength": 32},
                "wait_ms": {"type": "integer"},
            },
            "required": ["session_id"], "additionalProperties": False,
        }),
        "sandbox_close_session": Tool(lambda session_id: manager.close_session(session_id), {
            "type": "object",
            "properties": {"session_id": {"type": "string", "minLength": 32, "maxLength": 32}},
            "required": ["session_id"], "additionalProperties": False,
        }),
        "sandbox_collect_artifacts": Tool(lambda sandbox_id: manager.collect_artifacts(sandbox_id), {
            "type": "object",
            "properties": {"sandbox_id": {"type": "string", "minLength": 32, "maxLength": 32}},
            "required": ["sandbox_id"], "additionalProperties": False,
        }),
        "sandbox_destroy": Tool(lambda sandbox_id: manager.destroy(sandbox_id), {
            "type": "object",
            "properties": {"sandbox_id": {"type": "string", "minLength": 32, "maxLength": 32}},
            "required": ["sandbox_id"], "additionalProperties": False,
        }),
    }
    return ToolRunner(tools, max_calls=max_calls, max_call_bytes=24_000, max_result_bytes=manager.limits.artifact_bytes + 16_000)
