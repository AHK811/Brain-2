from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from brainlab.data.pack import PackConfig, pack_stream, split_shards, write_shards
from brainlab.data.shards import read_manifest


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seq_len": 0, "shard_tokens": 8, "eos_id": 1},
        {"seq_len": -1, "shard_tokens": 8, "eos_id": 1},
        {"seq_len": 4, "shard_tokens": 0, "eos_id": 1},
        {"seq_len": 4, "shard_tokens": -8, "eos_id": 1},
        {"seq_len": 4, "shard_tokens": 8, "eos_id": -1},
        {"seq_len": 4, "shard_tokens": 8, "eos_id": True},
        {"seq_len": True, "shard_tokens": 8, "eos_id": 1},
    ],
)
def test_pack_config_rejects_invalid_dimensions_and_eos(kwargs) -> None:
    with pytest.raises(ValueError):
        PackConfig(**kwargs)


@pytest.mark.parametrize(
    "document",
    [
        [-1, 2],
        [65536],
        [1.5, 2.0],
        [True, False],
        np.asarray([[1, 2]], dtype=np.int64),
    ],
)
def test_pack_stream_rejects_invalid_document_token_ids(document) -> None:
    cfg = PackConfig(seq_len=4, shard_tokens=8, eos_id=65535)
    with pytest.raises(ValueError):
        pack_stream([document], cfg)


def test_empty_document_is_valid_and_still_receives_eos() -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    packed = pack_stream([[]], cfg)
    assert packed.dtype == np.uint16
    assert packed.size == 0


@pytest.mark.parametrize(
    "stream,match",
    [
        (np.asarray([-1, 2, 3, 4], dtype=np.int64), "fit uint16"),
        (np.asarray([0.5, 1.5, 2.5, 3.5]), "integers"),
        (np.asarray([1, 2, 3]), "multiple of seq_len"),
    ],
)
def test_split_shards_rejects_invalid_stream_before_cast(stream, match) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    with pytest.raises(ValueError, match=match):
        split_shards(stream, cfg)


@pytest.mark.parametrize(
    "shard",
    [
        np.asarray([-1, 1, 2, 3], dtype=np.int64),
        np.asarray([65536, 1, 2, 3], dtype=np.int64),
        np.asarray([1.5, 2.5, 3.5, 4.5]),
        np.asarray([1, 2, 3]),
        np.asarray([], dtype=np.uint16),
        np.asarray([1, 2, 3, 4, 5, 6], dtype=np.uint16),
    ],
)
def test_write_shards_refuses_invalid_shards(tmp_path, shard) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    with pytest.raises(ValueError):
        write_shards([shard], tmp_path, "train", cfg)


def test_write_shards_refuses_to_overwrite_existing_indexes(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    write_shards([np.asarray([1, 2], dtype=np.uint16)], tmp_path, "train", cfg)
    with pytest.raises(FileExistsError):
        write_shards([np.asarray([3, 4], dtype=np.uint16)], tmp_path, "train", cfg)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"seq_len": 0}, "seq_len"),
        ({"n_tokens": 0}, "n_tokens"),
        ({"n_tokens": 3}, "whole non-empty sequences"),
        ({"n_tokens": True}, "n_tokens"),
    ],
)
def test_read_manifest_rejects_invalid_sequence_metadata(tmp_path, changes, match) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    written = write_shards([np.asarray([1, 2, 3, 4], dtype=np.uint16)], tmp_path, "train", cfg)
    manifest_path = written[0].with_suffix(".json")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw.update(changes)
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_manifest(manifest_path)



def test_token_shard_dtypes_are_explicitly_little_endian() -> None:
    from brainlab.data.pack import TOKEN_DTYPE as PACK_DTYPE
    from brainlab.data.shards import TOKEN_DTYPE as READER_DTYPE

    assert PACK_DTYPE["uint16"].str == "<u2"
    assert PACK_DTYPE["uint32"].str == "<u4"
    assert READER_DTYPE["uint16"].str == "<u2"
    assert READER_DTYPE["uint32"].str == "<u4"


def test_read_manifest_rejects_non_little_endian_token_shards(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    written = write_shards([np.asarray([1, 2, 3, 4], dtype=np.uint16)], tmp_path, "train", cfg)
    manifest_path = written[0].with_suffix(".json")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["byte_order"] = "big"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="little-endian"):
        read_manifest(manifest_path)



def test_write_shards_preflights_all_shards_before_creating_output(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    valid = np.asarray([1, 2, 3, 4], dtype=np.uint16)
    invalid = np.asarray([65536, 2, 3, 4], dtype=np.int64)
    out_dir = tmp_path / "new-output"

    with pytest.raises(ValueError, match="fit uint16"):
        write_shards([valid, invalid], out_dir, "train", cfg)

    assert not out_dir.exists(), "a later invalid shard must not leave earlier files or directories"


def test_write_shards_preflights_later_destination_conflicts(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    valid = np.asarray([1, 2, 3, 4], dtype=np.uint16)
    out_dir = tmp_path / "existing-output"
    out_dir.mkdir()
    conflict = out_dir / "000001.bin"
    conflict.write_bytes(b"existing data")

    with pytest.raises(FileExistsError):
        write_shards([valid, valid], out_dir, "train", cfg)

    assert not (out_dir / "000000.bin").exists(), "preflight must not write earlier valid shards"
    assert conflict.read_bytes() == b"existing data"


def test_write_shards_rolls_back_files_on_manifest_write_failure(tmp_path, monkeypatch) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    valid = np.asarray([1, 2, 3, 4], dtype=np.uint16)
    original_open = Path.open

    def failing_open(path, mode="r", *args, **kwargs):
        if path.name == "000000.json" and mode == "x":
            raise OSError("simulated manifest write failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    out_dir = tmp_path / "rollback-output"
    with pytest.raises(OSError, match="simulated manifest write failure"):
        write_shards([valid], out_dir, "train", cfg)

    assert not (out_dir / "000000.bin").exists()
    assert not (out_dir / "000000.json").exists()



def test_write_shards_streams_across_chunk_boundary_and_checksums(tmp_path) -> None:
    import hashlib

    from brainlab.data.pack import SHARD_WRITE_CHUNK_TOKENS

    n_tokens = SHARD_WRITE_CHUNK_TOKENS + 4
    cfg = PackConfig(seq_len=2, shard_tokens=n_tokens, eos_id=65535)
    shard = np.arange(n_tokens, dtype=np.uint16)
    written = write_shards([shard], tmp_path, "train", cfg)
    raw = written[0].read_bytes()
    manifest = json.loads(written[0].with_suffix(".json").read_text(encoding="utf-8"))

    assert np.frombuffer(raw, dtype="<u2").tolist() == shard.tolist()
    assert manifest["n_tokens"] == n_tokens
    assert manifest["sha256"] == hashlib.sha256(raw).hexdigest()


def test_write_shards_rejects_non_json_metadata_before_creating_output(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    out_dir = tmp_path / "metadata-output"
    with pytest.raises((TypeError, ValueError)):
        write_shards(
            [np.asarray([1, 2], dtype=np.uint16)],
            out_dir,
            "train",
            cfg,
            metadata={"invalid": object()},
        )
    assert not out_dir.exists()



def test_write_shards_snapshots_reused_iterator_buffers(tmp_path) -> None:
    cfg = PackConfig(seq_len=2, shard_tokens=4, eos_id=65535)
    reused = np.zeros(4, dtype=np.uint16)

    def shard_stream():
        reused[:] = [1, 2, 3, 4]
        yield reused
        reused[:] = [5, 6, 7, 8]
        yield reused

    written = write_shards(shard_stream(), tmp_path, "train", cfg)

    assert np.fromfile(written[0], dtype="<u2").tolist() == [1, 2, 3, 4]
    assert np.fromfile(written[1], dtype="<u2").tolist() == [5, 6, 7, 8]
