from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

TOKEN_DTYPE = {"uint16": np.dtype("<u2"), "uint32": np.dtype("<u4")}
SHARD_WRITE_CHUNK_TOKENS = 1 << 20


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_token_array(values: object, dtype: str, *, name: str = "token ids") -> np.ndarray:
    """Validate integer token IDs before any cast to an unsigned shard dtype."""
    if dtype not in TOKEN_DTYPE:
        raise ValueError(f"unsupported dtype {dtype}")
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if array.size and array.dtype.kind not in {"i", "u"}:
        raise ValueError(f"{name} must contain integers (booleans and floats are not token IDs)")
    if array.size:
        minimum, maximum = int(array.min()), int(array.max())
        limit = int(np.iinfo(TOKEN_DTYPE[dtype]).max)
        if minimum < 0 or maximum > limit:
            raise ValueError(f"{name} do not fit {dtype}: expected ids in 0..{limit}")
    return array


@dataclass(frozen=True)
class PackConfig:
    seq_len: int
    shard_tokens: int
    eos_id: int
    dtype: str = "uint16"

    def __post_init__(self) -> None:
        seq_len = _positive_int("seq_len", self.seq_len)
        shard_tokens = _positive_int("shard_tokens", self.shard_tokens)
        if isinstance(self.eos_id, (bool, np.bool_)) or not isinstance(self.eos_id, Integral) or int(self.eos_id) < 0:
            raise ValueError("eos_id must be a non-negative integer")
        if not isinstance(self.dtype, str) or self.dtype not in TOKEN_DTYPE:
            raise ValueError(f"unsupported dtype {self.dtype}")
        if shard_tokens % seq_len:
            raise ValueError(f"shard_tokens {shard_tokens} must be a multiple of seq_len {seq_len}")
        limit = int(np.iinfo(TOKEN_DTYPE[self.dtype]).max)
        if int(self.eos_id) > limit:
            raise ValueError(f"eos id {self.eos_id} does not fit {self.dtype}")
        object.__setattr__(self, "seq_len", seq_len)
        object.__setattr__(self, "shard_tokens", shard_tokens)
        object.__setattr__(self, "eos_id", int(self.eos_id))


def pack_stream(docs: Sequence[Sequence[int]], cfg: PackConfig) -> np.ndarray:
    parts: list[np.ndarray] = []
    total = 0
    for index, doc in enumerate(docs):
        arr = validate_token_array(doc, cfg.dtype, name=f"document {index} token ids")
        parts.append(arr.astype(np.int64, copy=False))
        parts.append(np.asarray([cfg.eos_id], dtype=np.int64))
        total += arr.size + 1
    if total == 0:
        return np.zeros(0, dtype=TOKEN_DTYPE[cfg.dtype])
    stream = np.concatenate(parts)
    usable = stream.size - (stream.size % cfg.seq_len)
    return stream[:usable].astype(TOKEN_DTYPE[cfg.dtype])


def split_shards(stream: np.ndarray, cfg: PackConfig) -> list[np.ndarray]:
    values = validate_token_array(stream, cfg.dtype, name="packed token stream")
    if values.size == 0:
        return []
    if values.size % cfg.seq_len:
        raise ValueError(f"packed token stream length {values.size} must be a multiple of seq_len {cfg.seq_len}")
    return [
        values[start : start + cfg.shard_tokens]
        for start in range(0, values.size, cfg.shard_tokens)
    ]


def write_shards(
    shards: Iterable[np.ndarray],
    out_dir: Path,
    split: str,
    cfg: PackConfig,
    source_files: Sequence[str] = (),
    start_index: int = 0,
    metadata: dict[str, object] | None = None,
) -> list[Path]:
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")
    if isinstance(start_index, (bool, np.bool_)) or not isinstance(start_index, Integral) or int(start_index) < 0:
        raise ValueError("start_index must be a non-negative integer")
    start_index = int(start_index)
    source_names = list(source_files)
    if any(not isinstance(item, str) for item in source_names):
        raise ValueError("source_files must contain only strings")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        # Fail on non-JSON metadata before creating the output directory.
        json.dumps(metadata, allow_nan=False)

    # Snapshot each yielded shard to a temporary disk spool during preflight.
    # This handles iterators that reuse a mutable array buffer without keeping
    # a second corpus-sized payload in RAM. No final output path is touched
    # until the complete iterable and all destination paths have been checked.
    with tempfile.TemporaryDirectory(prefix="brainlab-shard-preflight-") as temporary:
        spool_path = Path(temporary) / "shards.bin"
        prepared: list[tuple[Path, Path, int, int, int, str]] = []
        with spool_path.open("xb") as spool:
            for offset, shard in enumerate(shards):
                index = start_index + offset
                bin_path = out_dir / f"{index:06d}.bin"
                manifest_path = bin_path.with_suffix(".json")
                if (
                    bin_path.exists()
                    or bin_path.is_symlink()
                    or manifest_path.exists()
                    or manifest_path.is_symlink()
                ):
                    raise FileExistsError(f"refusing to overwrite existing shard {bin_path}")
                values = validate_token_array(shard, cfg.dtype, name=f"shard {index} token ids")
                if values.size == 0 or values.size > cfg.shard_tokens or values.size % cfg.seq_len:
                    raise ValueError(
                        f"shard {index} must contain 1..{cfg.shard_tokens} tokens "
                        f"in whole {cfg.seq_len}-token sequences"
                    )

                spool_offset = spool.tell()
                digest = hashlib.sha256()
                for start in range(0, int(values.size), SHARD_WRITE_CHUNK_TOKENS):
                    chunk = values[start : start + SHARD_WRITE_CHUNK_TOKENS]
                    little_endian = chunk.astype(TOKEN_DTYPE[cfg.dtype], copy=False)
                    raw = little_endian.tobytes(order="C")
                    spool.write(raw)
                    digest.update(raw)
                n_bytes = spool.tell() - spool_offset
                prepared.append(
                    (bin_path, manifest_path, int(values.size), spool_offset, n_bytes, digest.hexdigest())
                )

        if not prepared:
            return []

        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        created: list[Path] = []
        try:
            with spool_path.open("rb") as spool:
                for bin_path, manifest_path, n_tokens, spool_offset, n_bytes, checksum in prepared:
                    with bin_path.open("xb") as handle:
                        created.append(bin_path)
                        spool.seek(spool_offset)
                        remaining = n_bytes
                        while remaining:
                            block = spool.read(min(1 << 20, remaining))
                            if not block:
                                raise OSError(f"unexpected end of shard preflight spool for {bin_path}")
                            handle.write(block)
                            remaining -= len(block)

                    manifest = {
                        "n_tokens": n_tokens,
                        "seq_len": cfg.seq_len,
                        "dtype": cfg.dtype,
                        "split": split,
                        "byte_order": "little",
                        "row_major": True,
                        "source_files": source_names,
                        "sha256": checksum,
                    }
                    if metadata is not None:
                        manifest["metadata"] = metadata
                    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
                    with manifest_path.open("x", encoding="utf-8") as handle:
                        created.append(manifest_path)
                        handle.write(manifest_text)
                    written.append(bin_path)
        except BaseException:
            # Do not leave an indexable partial dataset after a failed write.
            for path in reversed(created):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return written


def pack_and_write(
    docs: Sequence[Sequence[int]],
    out_dir: Path,
    split: str,
    cfg: PackConfig,
    source_files: Sequence[str] = (),
) -> list[Path]:
    return write_shards(split_shards(pack_stream(docs, cfg), cfg), out_dir, split, cfg, source_files)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
