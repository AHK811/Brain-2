from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader
from safetensors.torch import save_file

from brainlab.data.multimodal import MultimodalFeatureDataset, collate_multimodal
from brainlab.export.to_safetensors import load_model, spec_from_checkpoint
from brainlab.model.multimodal import BrainMultimodalLM


@dataclass(frozen=True)
class MultimodalBatch:
    input_ids: Tensor
    targets: Tensor
    image_features: Tensor | None = None
    audio_features: Tensor | None = None
    loss_weights: Tensor | None = None
    image_mask: Tensor | None = None
    audio_mask: Tensor | None = None


@dataclass(frozen=True)
class MultimodalStepResult:
    loss: float
    grad_norm: float
    skipped: bool
    reason: str = ""


def build_adapter_optimizer(
    model: BrainMultimodalLM,
    *,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
) -> AdamW:
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")
    return AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)


def multimodal_train_step(
    model: BrainMultimodalLM,
    batch: MultimodalBatch,
    optimizer: Optimizer,
    *,
    grad_clip: float = 1.0,
    scaler: torch.amp.GradScaler | None = None,
    amp_dtype: torch.dtype | None = None,
) -> MultimodalStepResult:
    """Run one adapter/backbone step; media prefix positions receive no LM labels."""
    if grad_clip <= 0:
        raise ValueError("grad_clip must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    context = (
        torch.autocast(device_type=batch.input_ids.device.type, dtype=amp_dtype)
        if amp_dtype is not None else nullcontext()
    )
    with context:
        _, loss = model(
            batch.input_ids,
            batch.targets,
            batch.loss_weights,
            image_features=batch.image_features,
            audio_features=batch.audio_features,
            image_mask=batch.image_mask,
            audio_mask=batch.audio_mask,
        )
    if not torch.isfinite(loss):
        return MultimodalStepResult(float(loss.detach()), float("nan"), True, "non-finite loss")
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not parameters:
        optimizer.zero_grad(set_to_none=True)
        return MultimodalStepResult(float(loss.detach()), 0.0, True, "no trainable gradients")
    grad_norm = clip_grad_norm_(parameters, grad_clip)
    finite = bool(torch.isfinite(grad_norm)) and all(
        bool(torch.isfinite(parameter.grad).all()) for parameter in parameters
    )
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        return MultimodalStepResult(float(loss.detach()), float(grad_norm), True, "non-finite gradients")
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return MultimodalStepResult(float(loss.detach()), float(grad_norm), False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="brainlab-train-multimodal",
        description="Train Brain multimodal adapters over frozen, precomputed encoder features.",
    )
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", default="manifest.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--media-tokens", type=int, default=64)
    parser.add_argument("--adapter-heads", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--max-consecutive-skips", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pad-token-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="use CUDA FP16 autocast and GradScaler")
    return parser.parse_args(argv)


def _move_batch(raw: dict, device: torch.device) -> MultimodalBatch:
    def move(name: str):
        value = raw.get(name)
        return None if value is None else value.to(device, non_blocking=True)

    return MultimodalBatch(
        input_ids=move("input_ids"),
        targets=move("targets"),
        image_features=move("image_features"),
        audio_features=move("audio_features"),
        loss_weights=move("loss_weights"),
        image_mask=move("image_mask"),
        audio_mask=move("audio_mask"),
    )


def _save_adapter(
    model: BrainMultimodalLM,
    destination: Path,
    *,
    step: int,
    base_sha256: str,
    data_sha256: str,
    media_tokens: int,
    vision_feature_dim: int | None,
    audio_feature_dim: int | None,
) -> None:
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    if not state:
        raise ValueError("no modality adapter weights exist to save")
    metadata = {
        "brainlab.adapter_format": "brainlab-multimodal-adapter-v1",
        "brainlab.base_model_sha256": base_sha256,
        "brainlab.base_model_name": model.backbone.spec.name,
        "brainlab.dataset_manifest_sha256": data_sha256,
        "brainlab.step": str(step),
        "brainlab.media_tokens": str(media_tokens),
        "brainlab.vision_feature_dim": str(vision_feature_dim or 0),
        "brainlab.audio_feature_dim": str(audio_feature_dim or 0),
        "brainlab.backbone_frozen": "true",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    save_file(state, str(temporary), metadata=metadata)
    os.replace(temporary, destination)


def train(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for name in ("steps", "batch_size", "media_tokens", "adapter_heads", "save_every", "max_consecutive_skips"):
        if getattr(args, name) < 1:
            raise SystemExit(f"{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.seed < 0:
        raise SystemExit("num-workers and seed must be non-negative")
    if not torch.isfinite(torch.tensor(args.learning_rate)) or args.learning_rate <= 0:
        raise SystemExit("learning-rate must be finite and positive")
    if not torch.isfinite(torch.tensor(args.weight_decay)) or args.weight_decay < 0:
        raise SystemExit("weight-decay must be finite and non-negative")
    if not torch.isfinite(torch.tensor(args.grad_clip)) or args.grad_clip <= 0:
        raise SystemExit("grad-clip must be finite and positive")
    if not args.base_model.is_file():
        raise SystemExit(f"base model does not exist: {args.base_model}")
    if not args.data_root.is_dir():
        raise SystemExit(f"multimodal dataset directory does not exist: {args.data_root}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.amp and device.type != "cuda":
        raise SystemExit("--amp is supported only with CUDA")
    torch.manual_seed(args.seed)

    spec = spec_from_checkpoint(args.base_model)
    dataset = MultimodalFeatureDataset(
        args.data_root,
        split="train",
        manifest=args.manifest,
        vocab_size=spec.vocab_size,
    )
    first = dataset[0]
    vision_dim = int(first["image_features"].shape[-1]) if "image_features" in first else None
    audio_dim = int(first["audio_features"].shape[-1]) if "audio_features" in first else None
    for index, record in enumerate(dataset.records):
        if vision_dim is not None and record.get("image_features", {}).get("feature_dim") != vision_dim:
            raise SystemExit(f"image feature dimension differs in training record {index}")
        if audio_dim is not None and record.get("audio_features", {}).get("feature_dim") != audio_dim:
            raise SystemExit(f"audio feature dimension differs in training record {index}")

    backbone = load_model(args.base_model, device=str(device), dtype=torch.float32, spec=spec)
    model = BrainMultimodalLM(
        backbone,
        vision_feature_dim=vision_dim,
        audio_feature_dim=audio_dim,
        media_tokens=args.media_tokens,
        adapter_heads=args.adapter_heads,
    ).to(device)
    model.freeze_backbone()

    pad_token_id = args.pad_token_id if args.pad_token_id is not None else spec.vocab_size - 2
    if not 0 <= pad_token_id < spec.vocab_size:
        raise SystemExit("pad-token-id must be inside the model vocabulary")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=partial(collate_multimodal, pad_token_id=pad_token_id),
        pin_memory=device.type == "cuda",
    )
    if len(loader) == 0:
        raise SystemExit("training split does not contain a complete batch")
    optimizer = build_adapter_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp_dtype = torch.float16 if args.amp else None
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp) if args.amp else None
    manifest_path = (args.data_root / args.manifest).resolve()
    if not manifest_path.is_relative_to(args.data_root.resolve()):
        raise SystemExit("manifest path escapes data-root")
    base_sha = _sha256(args.base_model)
    data_sha = _sha256(manifest_path)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_log.jsonl"
    iterator = iter(loader)
    successful_steps = 0
    consecutive_skips = 0

    print(json.dumps({
        "event": "start",
        "base_model": spec.name,
        "base_model_sha256": base_sha,
        "dataset_manifest_sha256": data_sha,
        "train_examples": len(dataset),
        "vision_feature_dim": vision_dim,
        "audio_feature_dim": audio_dim,
        "device": str(device),
        "amp": args.amp,
        "steps": args.steps,
    }, sort_keys=True), flush=True)

    with log_path.open("a", encoding="utf-8") as log:
        while successful_steps < args.steps:
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)
            batch = _move_batch(raw_batch, device)
            result = multimodal_train_step(
                model,
                batch,
                optimizer,
                grad_clip=args.grad_clip,
                scaler=scaler,
                amp_dtype=amp_dtype,
            )
            if result.skipped:
                consecutive_skips += 1
            else:
                consecutive_skips = 0
                successful_steps += 1
            record = {
                "step": successful_steps,
                "loss": result.loss,
                "grad_norm": result.grad_norm,
                "skipped": result.skipped,
                "reason": result.reason,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            line = json.dumps(record, sort_keys=True)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if consecutive_skips >= args.max_consecutive_skips:
                raise RuntimeError(
                    f"{consecutive_skips} consecutive multimodal steps were skipped; stopping safely"
                )
            if successful_steps and successful_steps % args.save_every == 0 and not result.skipped:
                _save_adapter(
                    model,
                    args.out / f"adapter-step-{successful_steps:08d}.safetensors",
                    step=successful_steps,
                    base_sha256=base_sha,
                    data_sha256=data_sha,
                    media_tokens=args.media_tokens,
                    vision_feature_dim=vision_dim,
                    audio_feature_dim=audio_dim,
                )

    _save_adapter(
        model,
        args.out / "adapter-final.safetensors",
        step=successful_steps,
        base_sha256=base_sha,
        data_sha256=data_sha,
        media_tokens=args.media_tokens,
        vision_feature_dim=vision_dim,
        audio_feature_dim=audio_dim,
    )
    print(json.dumps({"event": "complete", "successful_steps": successful_steps}), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return train(argv)


if __name__ == "__main__":
    raise SystemExit(main())
