from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset


MANIFEST_FORMAT = "brainlab-multimodal-features"
MANIFEST_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class MultimodalFeatureDataset(Dataset):
    """JSONL examples with separately stored, hashed encoder-feature tensors.

    The first line is a versioned header. Every following line is an example with
    text token IDs, LM targets, source/license provenance, and one or more feature
    assets. An asset is a safetensors file containing exactly one tensor named
    'features' with shape [encoder_tokens, feature_dim]. Raw media stays outside
    the packed text-token shard format.
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        manifest: str = "manifest.jsonl",
        *,
        vocab_size: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        if vocab_size is not None and vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        self.root = Path(root).resolve()
        manifest_path = (self.root / manifest).resolve()
        if not manifest_path.is_relative_to(self.root):
            raise ValueError("manifest path must stay inside the dataset root")
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError("multimodal manifest is empty")
        header = json.loads(lines[0])
        self.header = header
        if (
            not isinstance(header, dict)
            or header.get("format") != MANIFEST_FORMAT
            or header.get("version") != MANIFEST_VERSION
        ):
            raise ValueError("unsupported Brain multimodal manifest format/version")
        self.vocab_size = vocab_size
        self.records: list[dict[str, Any]] = []
        seen: set[str] = set()
        source_splits: dict[tuple[str, str], str] = {}
        for line_number, raw in enumerate(lines[1:], 2):
            if not raw.strip():
                continue
            record = json.loads(raw)
            self._validate_record(record, line_number)
            record_id = record["id"]
            if record_id in seen:
                raise ValueError(f"duplicate multimodal record id {record_id!r}")
            seen.add(record_id)
            source = record["source"]
            source_key = (source["dataset"], source["source_id"])
            previous_split = source_splits.setdefault(source_key, record["split"])
            if previous_split != record["split"]:
                raise ValueError(
                    f"source {source_key!r} appears in both {previous_split!r} and {record['split']!r}"
                )
            if record["split"] == split:
                self.records.append(record)
        if not self.records:
            raise ValueError(f"manifest contains no {split!r} records")
        modality_sets = {
            tuple(key for key in ("image_features", "audio_features") if record.get(key) is not None)
            for record in self.records
        }
        if len(modality_sets) != 1:
            raise ValueError(
                f"{split} split mixes modality sets {sorted(modality_sets)}; "
                "prepare separate homogeneous feature manifests or bucket them before training"
            )

    def _validate_record(self, record: Any, line_number: int) -> None:
        if not isinstance(record, dict):
            raise ValueError(f"manifest line {line_number}: record must be an object")
        required = {"id", "split", "input_ids", "targets", "source"}
        missing = required - set(record)
        if missing:
            raise ValueError(f"manifest line {line_number}: missing {sorted(missing)}")
        if not isinstance(record["id"], str) or not record["id"]:
            raise ValueError(f"manifest line {line_number}: id must be non-empty text")
        if record["split"] not in {"train", "val", "test"}:
            raise ValueError(f"manifest line {line_number}: invalid split")
        ids, targets = record["input_ids"], record["targets"]
        if (
            not isinstance(ids, list)
            or not ids
            or not isinstance(targets, list)
            or len(ids) != len(targets)
        ):
            raise ValueError(f"manifest line {line_number}: input_ids/targets must be nonempty and aligned")
        if any(type(value) is not int or value < 0 for value in ids):
            raise ValueError(f"manifest line {line_number}: input_ids must be non-negative integers")
        if self.vocab_size is not None and any(value >= self.vocab_size for value in ids):
            raise ValueError(f"manifest line {line_number}: input token outside vocab_size")
        if any(type(value) is not int or value < -1 for value in targets):
            raise ValueError(f"manifest line {line_number}: targets must be token IDs or -1")
        if self.vocab_size is not None and any(value >= self.vocab_size for value in targets):
            raise ValueError(f"manifest line {line_number}: target token outside vocab_size")
        weights = record.get("loss_weights")
        if weights is not None and (
            not isinstance(weights, list)
            or len(weights) != len(ids)
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0
                for value in weights
            )
        ):
            raise ValueError(f"manifest line {line_number}: loss_weights must be finite, non-negative and aligned")
        if not any(
            target != -1 and (weights is None or float(weights[index]) > 0)
            for index, target in enumerate(targets)
        ):
            raise ValueError(
                f"manifest line {line_number}: each record needs at least one positively weighted target"
            )
        source = record["source"]
        if not isinstance(source, dict) or any(
            not isinstance(source.get(key), str) or not source[key]
            for key in ("dataset", "license", "source_id")
        ):
            raise ValueError(f"manifest line {line_number}: source requires dataset, license and source_id")
        modalities = [key for key in ("image_features", "audio_features") if record.get(key) is not None]
        if not modalities:
            raise ValueError(f"manifest line {line_number}: at least one media feature asset is required")
        for key in modalities:
            entry = record[key]
            if (
                not isinstance(entry, dict)
                or any(field not in entry for field in ("path", "sha256", "feature_dim"))
            ):
                raise ValueError(f"manifest line {line_number}: {key} requires path, sha256 and feature_dim")
            if not isinstance(entry["path"], str) or not isinstance(entry["sha256"], str):
                raise ValueError(f"manifest line {line_number}: invalid {key} path/checksum")
            if len(entry["sha256"]) != 64 or any(ch not in "0123456789abcdef" for ch in entry["sha256"]):
                raise ValueError(f"manifest line {line_number}: {key} sha256 must be lowercase hex")
            if type(entry["feature_dim"]) is not int or entry["feature_dim"] <= 0:
                raise ValueError(f"manifest line {line_number}: feature_dim must be positive")
            path = (self.root / entry["path"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"manifest line {line_number}: {key} path escapes dataset root")
            if not path.is_file():
                raise FileNotFoundError(path)

    def __len__(self) -> int:
        return len(self.records)

    def _features(self, entry: dict[str, Any]) -> torch.Tensor:
        path = (self.root / entry["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("media feature path escapes dataset root")
        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"media feature checksum mismatch: {entry['path']}")
        tensors = load_file(str(path), device="cpu")
        if set(tensors) != {"features"}:
            raise ValueError(f"{entry['path']}: expected exactly one 'features' tensor")
        features = tensors["features"]
        if (
            features.ndim != 2
            or features.shape[0] < 1
            or features.shape[1] != entry["feature_dim"]
        ):
            raise ValueError(f"{entry['path']}: invalid feature shape {tuple(features.shape)}")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError(f"{entry['path']}: features must be finite floating-point values")
        return features.contiguous()

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        item: dict[str, Any] = {
            "id": record["id"],
            "input_ids": torch.tensor(record["input_ids"], dtype=torch.long),
            "targets": torch.tensor(record["targets"], dtype=torch.long),
            "source": record["source"],
        }
        if "loss_weights" in record:
            item["loss_weights"] = torch.tensor(record["loss_weights"], dtype=torch.float32)
        for key in ("image_features", "audio_features"):
            if record.get(key) is not None:
                item[key] = self._features(record[key])
        return item


def collate_multimodal(
    examples: list[dict[str, Any]],
    *,
    pad_token_id: int,
) -> dict[str, Any]:
    """Pad text and variable-length encoder features; bucket examples by modality set."""
    if not examples:
        raise ValueError("cannot collate an empty multimodal batch")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer")
    modality_sets = [
        tuple(key for key in ("image_features", "audio_features") if key in item)
        for item in examples
    ]
    if any(value != modality_sets[0] for value in modality_sets):
        raise ValueError("batch examples must share the same modalities; bucket by modality set")
    batch_size = len(examples)
    max_text = max(item["input_ids"].numel() for item in examples)
    input_ids = torch.full((batch_size, max_text), pad_token_id, dtype=torch.long)
    targets = torch.full((batch_size, max_text), -1, dtype=torch.long)
    loss_weights = torch.zeros((batch_size, max_text), dtype=torch.float32)
    for row, item in enumerate(examples):
        length = item["input_ids"].numel()
        input_ids[row, :length] = item["input_ids"]
        targets[row, :length] = item["targets"]
        if "loss_weights" in item:
            loss_weights[row, :length] = item["loss_weights"]
        else:
            loss_weights[row, :length] = item["targets"].ne(-1).float()

    batch: dict[str, Any] = {
        "input_ids": input_ids,
        "targets": targets,
        "loss_weights": loss_weights,
    }
    for key, mask_key in (("image_features", "image_mask"), ("audio_features", "audio_mask")):
        if key not in modality_sets[0]:
            continue
        feature_dim = examples[0][key].shape[1]
        if any(item[key].shape[1] != feature_dim for item in examples):
            raise ValueError(f"{key} feature dimensions differ within the batch")
        max_features = max(item[key].shape[0] for item in examples)
        padded = torch.zeros((batch_size, max_features, feature_dim), dtype=examples[0][key].dtype)
        mask = torch.zeros((batch_size, max_features), dtype=torch.bool)
        for row, item in enumerate(examples):
            count = item[key].shape[0]
            padded[row, :count] = item[key]
            mask[row, :count] = True
        batch[key] = padded
        batch[mask_key] = mask
    return batch
