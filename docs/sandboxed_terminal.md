# Sandboxed terminal for Brain-2

This document describes the opt-in terminal runtime added by the sandboxed-terminal research branch.

## Requirements

- Linux/POSIX host.
- Rootless Podman.
- cgroups v2, so CPU, memory, and PID quotas are enforced.
- A trusted runner image already present in the local Podman image store.
- The runner image must be immutable and contain a shell at /bin/sh and sleep at /bin/sleep.
- A workspace that does not contain credentials or unreviewed secrets.

The runtime refuses non-rootless Podman, cgroups v1, mutable image tags, symlinks in the source workspace, and probable plaintext secrets detected in text files.

## Build and pin a runner image

Create a runner image as part of your trusted environment build. The repository includes sandbox/Containerfile and scripts/build_sandbox_image.sh, which builds a basic Python, C/C++, Rust, JavaScript and static-analysis image. Supply a trusted base image pinned by digest. The build script pulls that exact base digest and prints the resulting local immutable image ID. Run it with bash scripts/build_sandbox_image.sh registry.example/python:3.12-slim@sha256:<64-hex-digest>. It requires rootless Podman and cgroups v2. Extend the Containerfile only with reviewed tools and dependencies; never bake credentials into the image.

Tag and push the image through your normal trusted image pipeline, then resolve and record its immutable sha256 digest. The agent accepts an image reference such as:

registry.example/brain2-runner:2026-12@sha256:<64-hex-digest>

The runtime accepts either a registry reference ending in @sha256:<64-hex-digest> or a local immutable image ID in the form sha256:<64-hex-digest>. The build script prints the local image ID for --sandbox-image. Runtime uses --pull=never; it does not pull images automatically. This keeps image provenance and network access outside model control.

Because the sandbox network is disabled, runtime package installation from public registries will not work. Preinstall needed dependencies into the trusted image or prepare them in the copied workspace using a separate, explicitly authorized workflow.

## Run the local agent

Example:

brainlab-agent --model dist/brain2/model.safetensors --tokenizer-dir data/tokenizer-64k --workspace ./project --prompt "Inspect the project and run its tests" --sandbox-image registry.example/brain2-runner:2026-12@sha256:<digest>

The local and remote agent CLIs both accept --sandbox-image and add these tools only when it is configured:

- sandbox_create
- sandbox_exec
- sandbox_open_session
- sandbox_write_session
- sandbox_read_session
- sandbox_close_session
- sandbox_collect_artifacts
- sandbox_destroy

One-shot process calls use an argv array, for example:

["python", "-m", "pytest", "-q"]

The argv elements are passed directly to Podman; the host never interpolates a model-supplied command into a host shell. Interactive terminal sessions run /bin/sh inside the container.

## Isolation controls

The runtime configures:
- Rootless Podman and keep-id user namespace.
- No network.
- Read-only container root filesystem.
- A separate writable copy of the selected workspace held in a container tmpfs with explicit byte and inode limits. The source checkout is never mounted writable.
- No host home, credentials, Docker socket, or unrelated project mounts.
- All Linux capabilities dropped.
- no-new-privileges.
- Podman default seccomp profile and host MAC policy when available.
- cgroups v2 CPU, memory and PID limits.
- Bounded command lifetime and combined output.
- Bounded PTY sessions with idle and absolute lifetime limits.
- Private temporary filesystem.
- Teardown on explicit destroy and normal CLI shutdown.

The source checkout is not mounted into the container. The sandbox runtime makes a bounded seed copy, transfers it into a size- and inode-limited tmpfs at `/workspace`, and removes the host seed copy. Commands therefore cannot fill the host filesystem through a writable bind mount. Artifacts are exported as a streaming tar archive into a private temporary directory. Every member path, type, apparent size, count and cumulative byte total is validated before its contents are written to host staging; sparse oversized files are rejected before expansion. The export is converted into bounded diffs and then discarded. It excludes common credential/dependency directories and filenames, rejects symlinks, and fails closed if a text file contains a probable secret according to Brain-2's heuristic secret detector.

## Artifact workflow

sandbox_collect_artifacts returns bounded text diffs between the initial snapshot and the sandbox workspace. It does not copy changes back to the host checkout.

Review the diffs. Apply approved changes through the repository editing tools, which retain their host-side approval checks. Destroy the sandbox when finished. The CLI also registers best-effort cleanup at normal process exit.

## Limits and caveats

- This is an opt-in developer feature, not a multi-tenant production sandbox.
- A rootless container is useful isolation but is not equivalent to a microVM or dedicated machine.
- Linux kernel vulnerabilities and runtime misconfiguration remain part of the threat model.
- Network access is disabled; no internet-based scanning or package downloads are supported.
- The runtime requires an image with /bin/sh and /bin/sleep.
- If the CLI is killed abruptly (for example SIGKILL), inspect containers labelled io.brain2.managed=true and remove orphaned containers after confirming their ownership.
- A full rootless Podman integration test on the target host is required before production use.
- Workspace secret detection is heuristic, not a substitute for a dedicated secret scanner.
