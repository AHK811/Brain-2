from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from brainlab.data.multimodal import MultimodalFeatureDataset, collate_multimodal


def _write_dataset(root: Path) -> None:
    features = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    asset = root / "features" / "image.safetensors"
    asset.parent.mkdir(parents=True)
    save_file({"features": features}, str(asset))
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    header = {"format": "brainlab-multimodal-features", "version": 1}
    record = {
        "id": "img-1",
        "split": "train",
        "input_ids": [1, 2, 3],
        "targets": [2, 3, 4],
        "source": {"dataset": "fixture", "license": "CC-BY-4.0", "source_id": "doc-1"},
        "image_features": {
            "path": "features/image.safetensors",
            "sha256": digest,
            "feature_dim": 3,
        },
    }
    (root / "manifest.jsonl").write_text(
        json.dumps(header) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )


def test_multimodal_manifest_loads_hashed_features_and_collates(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    dataset = MultimodalFeatureDataset(tmp_path, split="train", vocab_size=8)
    item = dataset[0]
    batch = collate_multimodal([item, item], pad_token_id=0)
    assert batch["input_ids"].shape == (2, 3)
    assert batch["image_features"].shape == (2, 6, 3)
    assert batch["image_mask"].all()
    assert batch["loss_weights"].shape == (2, 3)


def test_multimodal_manifest_rejects_media_path_traversal(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    path = tmp_path / "manifest.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["image_features"]["path"] = "../outside.safetensors"
    path.write_text(lines[0] + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes dataset root"):
        MultimodalFeatureDataset(tmp_path)


def test_multimodal_manifest_rejects_checksum_mismatch(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    asset = tmp_path / "features" / "image.safetensors"
    save_file({"features": torch.ones(2, 3)}, str(asset))
    dataset = MultimodalFeatureDataset(tmp_path, split="train")
    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset[0]


def test_multimodal_manifest_rejects_bad_tokens_or_nonfinite_weights(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    path = tmp_path / "manifest.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["input_ids"][0] = 9
    row["loss_weights"] = [1.0, float("nan"), 1.0]
    path.write_text(lines[0] + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside vocab_size"):
        MultimodalFeatureDataset(tmp_path, vocab_size=8)


def test_collate_refuses_mixed_modality_sets() -> None:
    base = {
        "input_ids": torch.tensor([1, 2]),
        "targets": torch.tensor([2, 3]),
        "image_features": torch.ones(2, 4),
    }
    text_audio = {
        "input_ids": torch.tensor([1, 2]),
        "targets": torch.tensor([2, 3]),
        "audio_features": torch.ones(2, 5),
    }
    with pytest.raises(ValueError, match="share the same modalities"):
        collate_multimodal([base, text_audio], pad_token_id=0)


def test_multimodal_manifest_rejects_records_without_positive_supervision(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    path = tmp_path / "manifest.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["targets"] = [-1, -1, -1]
    path.write_text(lines[0] + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positively weighted target"):
        MultimodalFeatureDataset(tmp_path)

