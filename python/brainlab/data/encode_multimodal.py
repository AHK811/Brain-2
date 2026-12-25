from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import save_file

from brainlab.data.multimodal import MANIFEST_FORMAT, MANIFEST_VERSION, MultimodalFeatureDataset
from brainlab.model.pretrained_encoders import FrozenSigLIP2Encoder, FrozenWhisperEncoder


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_asset(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("media asset path must be non-empty text")
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"media asset must be a file inside source-root: {value}")
    return path


def _image(path: Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("install the encoders extra to preprocess images") from exc
    with Image.open(path) as image:
        return image.convert("RGB")


def _audio(path: Path):
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("install the encoders extra to preprocess audio") from exc
    waveform, rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1, dtype=np.float32) if waveform.shape[1] > 1 else waveform[:, 0]
    return waveform, int(rate)


def encode_feature_manifest(
    source_root: Path,
    source_manifest: Path,
    output_root: Path,
    *,
    vision_encoder=None,
    audio_encoder=None,
    vision_model_id: str = "google/siglip2-base-patch16-224",
    audio_model_id: str = "openai/whisper-tiny",
    device: str = "cpu",
    image_loader=_image,
    audio_loader=_audio,
) -> Path:
    """Encode raw media into hashed feature assets; output is compatible with the adapter trainer."""
    root = Path(source_root).resolve()
    source = Path(source_manifest).resolve()
    destination = Path(output_root).resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError("source-manifest must be a file inside source-root")
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    lines = source.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("source manifest is empty")
    header = json.loads(lines[0])
    if not isinstance(header, dict) or header.get("format") != "brainlab-multimodal-source" or header.get("version") != 1:
        raise ValueError("unsupported source manifest format/version")
    records = [json.loads(line) for line in lines[1:] if line.strip()]
    if not records:
        raise ValueError("source manifest has no records")
    seen = set()
    modality_sets = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each source manifest record must be an object")
        if any(key not in record for key in ("id", "split", "input_ids", "targets", "source")):
            raise ValueError("each source record needs id, split, input_ids, targets and source")
        if not isinstance(record["id"], str) or not record["id"] or record["id"] in seen:
            raise ValueError("source record IDs must be unique non-empty strings")
        seen.add(record["id"])
        modes = tuple(k for k in ("image_path", "audio_path") if record.get(k) is not None)
        if not modes:
            raise ValueError(f"record {record['id']} has no media")
        modality_sets.add(modes)
    if len(modality_sets) != 1:
        raise ValueError("use separate manifests for vision-only, audio-only or joint image+audio data")
    modes = next(iter(modality_sets))
    if "image_path" in modes and vision_encoder is None:
        vision_encoder = FrozenSigLIP2Encoder(vision_model_id, device=device)
    if "audio_path" in modes and audio_encoder is None:
        audio_encoder = FrozenWhisperEncoder(audio_model_id, device=device)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=destination.name + ".stage-", dir=destination.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        feature_records = []
        for record in records:
            item = {k: record[k] for k in ("id", "split", "input_ids", "targets", "source", "loss_weights") if k in record}
            provenance = {}
            stem = hashlib.sha256(record["id"].encode()).hexdigest()[:20]
            if "image_path" in modes:
                raw = resolve_asset(root, record["image_path"])
                with torch.inference_mode():
                    output = vision_encoder([image_loader(raw)])
                if output.ndim != 3 or output.shape[0] != 1:
                    raise ValueError(f"{record['id']}: vision features must be [1,N,D]")
                features = output[0].detach().cpu().float().contiguous()
                if features.shape[0] < 1 or not torch.isfinite(features).all():
                    raise ValueError(f"{record['id']}: invalid vision features")
                path = stage / "features" / f"{stem}-image.safetensors"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_file({"features": features}, str(path))
                item["image_features"] = {
                    "path": path.relative_to(stage).as_posix(),
                    "sha256": digest_file(path),
                    "feature_dim": int(features.shape[1]),
                }
                provenance["image"] = {
                    "source_path": raw.relative_to(root).as_posix(),
                    "source_sha256": digest_file(raw),
                }
            if "audio_path" in modes:
                raw = resolve_asset(root, record["audio_path"])
                waveform, rate = audio_loader(raw)
                if rate != 16000:
                    raise ValueError(f"{record['id']}: audio must be resampled to 16000 Hz first")
                if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
                    raise ValueError(f"{record['id']}: audio must be nonempty, mono and finite")
                with torch.inference_mode():
                    output = audio_encoder([waveform], sampling_rate=rate)
                if output.ndim != 3 or output.shape[0] != 1:
                    raise ValueError(f"{record['id']}: audio features must be [1,N,D]")
                features = output[0].detach().cpu().float().contiguous()
                if features.shape[0] < 1 or not torch.isfinite(features).all():
                    raise ValueError(f"{record['id']}: invalid audio features")
                path = stage / "features" / f"{stem}-audio.safetensors"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_file({"features": features}, str(path))
                item["audio_features"] = {
                    "path": path.relative_to(stage).as_posix(),
                    "sha256": digest_file(path),
                    "feature_dim": int(features.shape[1]),
                }
                provenance["audio"] = {
                    "source_path": raw.relative_to(root).as_posix(),
                    "source_sha256": digest_file(raw),
                    "sampling_rate": rate,
                }
            item["media_provenance"] = provenance
            feature_records.append(item)

        output_header = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "source_manifest_sha256": digest_file(source),
            "vision_model": vision_model_id if "image_path" in modes else None,
            "audio_model": audio_model_id if "audio_path" in modes else None,
        }
        manifest = stage / "manifest.jsonl"
        with manifest.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(output_header, sort_keys=True) + "\n")
            for record in feature_records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        MultimodalFeatureDataset(stage, split="train")
        os.replace(stage, destination)
    return destination


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="brainlab-encode-multimodal")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision-model", default="google/siglip2-base-patch16-224")
    parser.add_argument("--audio-model", default="openai/whisper-tiny")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    output = encode_feature_manifest(
        args.source_root, args.source_manifest, args.out,
        vision_model_id=args.vision_model,
        audio_model_id=args.audio_model,
        device=args.device,
    )
    print(json.dumps({"out": str(output), "manifest": str(output / "manifest.jsonl")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
