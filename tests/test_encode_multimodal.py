from __future__ import annotations

import json
from pathlib import Path

import torch

from brainlab.data.encode_multimodal import encode_feature_manifest
from brainlab.data.multimodal import MultimodalFeatureDataset


class FakeVision:
    def __call__(self, images):
        return torch.ones(len(images), 5, 7)


def test_precompute_emits_hash_checked_feature_manifest(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    (root / "image.bin").write_bytes(b"image")
    header = {"format": "brainlab-multimodal-source", "version": 1}
    record = {
        "id": "image-1",
        "split": "train",
        "input_ids": [1, 2],
        "targets": [2, 3],
        "source": {"dataset": "fixture", "license": "CC-BY-4.0", "source_id": "repo-1"},
        "image_path": "image.bin",
    }
    manifest = root / "source.jsonl"
    manifest.write_text(json.dumps(header) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    out = encode_feature_manifest(
        root, manifest, tmp_path / "features",
        vision_encoder=FakeVision(),
        image_loader=lambda path: path.read_bytes(),
    )
    item = MultimodalFeatureDataset(out, split="train", vocab_size=4)[0]
    assert item["image_features"].shape == (5, 7)
    assert item["id"] == "image-1"


def test_precompute_rejects_media_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    header = {"format": "brainlab-multimodal-source", "version": 1}
    record = {
        "id": "image-1",
        "split": "train",
        "input_ids": [1],
        "targets": [2],
        "source": {"dataset": "fixture", "license": "CC0", "source_id": "repo-1"},
        "image_path": "../outside.bin",
    }
    manifest = root / "source.jsonl"
    manifest.write_text(json.dumps(header) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    try:
        encode_feature_manifest(
            root, manifest, tmp_path / "features",
            vision_encoder=FakeVision(),
            image_loader=lambda path: path,
        )
    except ValueError as error:
        assert "inside source-root" in str(error)
    else:
        raise AssertionError("media path traversal must fail")
