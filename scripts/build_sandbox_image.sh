#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 registry/image:tag@sha256:<64-hex-digest>" >&2
  exit 2
fi
BASE_IMAGE="$1"
if [[ ! "$BASE_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]; then
  echo "base image must be pinned by sha256 digest" >&2
  exit 2
fi
if ! command -v podman >/dev/null 2>&1; then
  echo "Podman is required." >&2
  exit 2
fi
if [[ "$(podman info --format '{{.Host.Security.Rootless}}')" != "true" ]]; then
  echo "Rootless Podman is required." >&2
  exit 2
fi
if [[ "$(podman info --format '{{.Host.CgroupsVersion}}')" != "v2" ]]; then
  echo "cgroups v2 is required." >&2
  exit 2
fi

podman pull "$BASE_IMAGE"
podman build --pull=never \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --file sandbox/Containerfile \
  --tag localhost/brain2-runner:dev \
  .

IMAGE_ID="$(podman image inspect --format '{{.Id}}' localhost/brain2-runner:dev)"
if [[ ! "$IMAGE_ID" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "Podman did not return a valid immutable image ID." >&2
  exit 1
fi

printf 'Runner image ID (pass this to --sandbox-image):\n%s\n' "$IMAGE_ID"
