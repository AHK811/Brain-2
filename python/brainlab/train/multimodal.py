from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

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
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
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
    """One optimizer step; media-prefix positions carry no language-model labels."""
    if not math.isfinite(grad_clip) or grad_clip <= 0:
        raise ValueError("grad_clip must be finite and positive")
    optimizer.zero_grad(set_to_none=True)
    if batch.targets.shape != batch.input_ids.shape:
        raise ValueError("targets must have the same shape as input_ids")
    supervised = batch.targets.ne(-1)
    if batch.loss_weights is not None:
        if batch.loss_weights.shape != batch.targets.shape:
            raise ValueError("loss_weights must have the same shape as targets")
        if not torch.isfinite(batch.loss_weights).all() or (batch.loss_weights < 0).any():
            raise ValueError("loss_weights must be finite and non-negative")
        supervised = supervised & batch.loss_weights.gt(0)
    if not bool(supervised.any()):
        return MultimodalStepResult(0.0, 0.0, True, "no supervised tokens")
    model.train()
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
        if scaler is not None:
            scaler.update()
        return MultimodalStepResult(float(loss.detach()), 0.0, True, "no trainable gradients")
    grad_norm = clip_grad_norm_(parameters, grad_clip)
    finite = bool(torch.isfinite(grad_norm)) and all(
        bool(torch.isfinite(parameter.grad).all()) for parameter in parameters
    )
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        return MultimodalStepResult(
            float(loss.detach()),
            float(grad_norm),
            True,
            "non-finite gradients",
        )
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return MultimodalStepResult(float(loss.detach()), float(grad_norm), False)


def prepare_output_directory(path: Path) -> Path:
    """Create a fresh run directory; resume/overwrite is deliberately unsupported."""
    destination = Path(path)
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"run output path is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(
                f"run output directory is not empty: {destination}; "
                "choose a new directory because adapter-training resume is not implemented"
            )
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _finite_metric(value: float) -> float | None:
    """Make optional numerical diagnostics safe for strict JSON serialization."""
    return float(value) if math.isfinite(value) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


@torch.no_grad()
def evaluate(
    model: BrainMultimodalLM,
    loader: DataLoader,
    *,
    device: torch.device,
    max_batches: int,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float | None]:
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    was_training = model.training
    model.eval()
    loss_total = 0.0
    weight_total = 0.0
    batches = 0
    try:
        for index, raw in enumerate(loader):
            if index >= max_batches:
                break
            batch = _move_batch(raw, device)
            context = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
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
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"validation produced a non-finite loss at batch {index}")
            weights = batch.targets.ne(-1).float()
            if batch.loss_weights is not None:
                weights = weights * batch.loss_weights
            count = float(weights.sum().detach())
            if count <= 0:
                continue
            loss_total += float(loss.detach().float()) * count
            weight_total += count
            batches += 1
    finally:
        model.train(was_training)
    if weight_total <= 0:
        raise RuntimeError("validation produced no labelled tokens")
    mean_loss = loss_total / weight_total
    try:
        perplexity: float | None = math.exp(mean_loss)
    except OverflowError:
        perplexity = None
    return {
        "val_loss": mean_loss,
        "val_ppl": perplexity,
        "val_tokens": weight_total,
        "val_batches": float(batches),
    }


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
    encoder_header: dict,
    validation_loss: float | None = None,
) -> None:
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise ValueError("adapter checkpoint save requires a frozen language backbone")
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    if not state:
        raise ValueError("no modality adapter weights exist to save")
    adapter_heads = {
        adapter.cross_attention.num_heads
        for adapter in (model.vision_adapter, model.audio_adapter)
        if adapter is not None
    }
    if len(adapter_heads) != 1:
        raise ValueError("configured modality adapters must use the same attention-head count")
    if vision_feature_dim is not None and not encoder_header.get("vision_model"):
        raise ValueError("vision encoder ID is required in the adapter training manifest")
    if audio_feature_dim is not None and not encoder_header.get("audio_model"):
        raise ValueError("audio encoder ID is required in the adapter training manifest")
    metadata = {
        "brainlab.adapter_format": "brainlab-multimodal-adapter-v2",
        "brainlab.adapter_heads": str(next(iter(adapter_heads))),
        "brainlab.base_model_sha256": base_sha256,
        "brainlab.base_model_name": model.backbone.spec.name,
        "brainlab.dataset_manifest_sha256": data_sha256,
        "brainlab.step": str(step),
        "brainlab.media_tokens": str(media_tokens),
        "brainlab.vision_feature_dim": str(vision_feature_dim or 0),
        "brainlab.audio_feature_dim": str(audio_feature_dim or 0),
        "brainlab.vision_encoder": str(encoder_header.get("vision_model") or ""),
        "brainlab.audio_encoder": str(encoder_header.get("audio_model") or ""),
        "brainlab.validation_loss": "" if validation_loss is None else repr(validation_loss),
        "brainlab.backbone_frozen": "true",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    try:
        save_file(state, str(temporary), metadata=metadata)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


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
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--max-consecutive-skips", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pad-token-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="use CUDA FP16 autocast and GradScaler")
    return parser.parse_args(argv)


def train(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for name in (
        "steps",
        "batch_size",
        "media_tokens",
        "adapter_heads",
        "eval_every",
        "eval_batches",
        "save_every",
        "max_consecutive_skips",
    ):
        if getattr(args, name) < 1:
            raise SystemExit(f"{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.seed < 0 or args.warmup_steps < 0:
        raise SystemExit("num-workers, seed and warmup-steps must be non-negative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("learning-rate must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise SystemExit("weight-decay must be finite and non-negative")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise SystemExit("grad-clip must be finite and positive")
    if not math.isfinite(args.min_lr_ratio) or not 0 <= args.min_lr_ratio <= 1:
        raise SystemExit("min-lr-ratio must be between 0 and 1")
    if not args.base_model.is_file():
        raise SystemExit(f"base model does not exist: {args.base_model}")
    if not args.data_root.is_dir():
        raise SystemExit(f"multimodal dataset directory does not exist: {args.data_root}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.amp and device.type != "cuda":
        raise SystemExit("--amp is supported only with CUDA")
    torch.manual_seed(args.seed)

    spec = spec_from_checkpoint(args.base_model)
    train_data = MultimodalFeatureDataset(
        args.data_root,
        split="train",
        manifest=args.manifest,
        vocab_size=spec.vocab_size,
    )
    val_data = MultimodalFeatureDataset(
        args.data_root,
        split="val",
        manifest=args.manifest,
        vocab_size=spec.vocab_size,
    )
    train_first = train_data[0]
    val_first = val_data[0]
    vision_dim = int(train_first["image_features"].shape[-1]) if "image_features" in train_first else None
    audio_dim = int(train_first["audio_features"].shape[-1]) if "audio_features" in train_first else None
    val_vision_dim = int(val_first["image_features"].shape[-1]) if "image_features" in val_first else None
    val_audio_dim = int(val_first["audio_features"].shape[-1]) if "audio_features" in val_first else None
    if (vision_dim, audio_dim) != (val_vision_dim, val_audio_dim):
        raise SystemExit("train and validation modality sets/feature dimensions must match")
    for split_name, dataset in (("train", train_data), ("val", val_data)):
        for index, record in enumerate(dataset.records):
            if vision_dim is not None and record.get("image_features", {}).get("feature_dim") != vision_dim:
                raise SystemExit(f"{split_name} image feature dimension differs at record {index}")
            if audio_dim is not None and record.get("audio_features", {}).get("feature_dim") != audio_dim:
                raise SystemExit(f"{split_name} audio feature dimension differs at record {index}")

    prepare_output_directory(args.out)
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
    collator = partial(collate_multimodal, pad_token_id=pad_token_id)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise SystemExit("training and validation splits must each contain at least one batch")

    optimizer = build_adapter_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    warmup_steps = min(args.warmup_steps, max(args.steps - 1, 0))

    def lr_factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-6)
        progress = min(
            max((step - warmup_steps) / max(args.steps - warmup_steps, 1), 0.0),
            1.0,
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    amp_dtype = torch.float16 if args.amp else None
    scaler = torch.amp.GradScaler("cuda", enabled=True) if args.amp else None

    manifest_path = (args.data_root / args.manifest).resolve()
    if not manifest_path.is_relative_to(args.data_root.resolve()):
        raise SystemExit("manifest path escapes data-root")
    base_sha = _sha256(args.base_model)
    data_sha = _sha256(manifest_path)
    log_path = args.out / "train_log.jsonl"

    print(json.dumps({
        "event": "start",
        "base_model": spec.name,
        "base_model_sha256": base_sha,
        "dataset_manifest_sha256": data_sha,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "vision_feature_dim": vision_dim,
        "audio_feature_dim": audio_dim,
        "vision_encoder": train_data.header.get("vision_model"),
        "audio_encoder": train_data.header.get("audio_model"),
        "device": str(device),
        "amp": args.amp,
        "steps": args.steps,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
    }, sort_keys=True), flush=True)

    iterator = iter(train_loader)
    successful_steps = 0
    consecutive_skips = 0
    best_val_loss = float("inf")
    last_val: dict[str, float] | None = None

    with log_path.open("x", encoding="utf-8") as log:
        while successful_steps < args.steps:
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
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
                scheduler.step()
            record = {
                "event": "train",
                "step": successful_steps,
                "loss": _finite_metric(result.loss),
                "grad_norm": _finite_metric(result.grad_norm),
                "skipped": result.skipped,
                "reason": result.reason,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            line = json.dumps(record, sort_keys=True, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if consecutive_skips >= args.max_consecutive_skips:
                raise RuntimeError(
                    f"{consecutive_skips} consecutive multimodal steps were skipped; stopping safely"
                )
            if not result.skipped and successful_steps % args.eval_every == 0:
                last_val = evaluate(
                    model,
                    val_loader,
                    device=device,
                    max_batches=args.eval_batches,
                    amp_dtype=amp_dtype,
                )
                validation_event = {
                    "event": "validation",
                    "step": successful_steps,
                    **last_val,
                }
                log_line = json.dumps(validation_event, sort_keys=True, allow_nan=False)
                log.write(log_line + "\n")
                log.flush()
                print(log_line, flush=True)
                if last_val["val_loss"] < best_val_loss:
                    best_val_loss = last_val["val_loss"]
                    _save_adapter(
                        model,
                        args.out / "adapter-best.safetensors",
                        step=successful_steps,
                        base_sha256=base_sha,
                        data_sha256=data_sha,
                        media_tokens=args.media_tokens,
                        vision_feature_dim=vision_dim,
                        audio_feature_dim=audio_dim,
                        encoder_header=train_data.header,
                        validation_loss=best_val_loss,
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
                    encoder_header=train_data.header,
                    validation_loss=None if last_val is None else last_val["val_loss"],
                )

    if last_val is None or successful_steps % args.eval_every != 0:
        last_val = evaluate(
            model,
            val_loader,
            device=device,
            max_batches=args.eval_batches,
            amp_dtype=amp_dtype,
        )
        if last_val["val_loss"] < best_val_loss:
            best_val_loss = last_val["val_loss"]
            _save_adapter(
                model,
                args.out / "adapter-best.safetensors",
                step=successful_steps,
                base_sha256=base_sha,
                data_sha256=data_sha,
                media_tokens=args.media_tokens,
                vision_feature_dim=vision_dim,
                audio_feature_dim=audio_dim,
                encoder_header=train_data.header,
                validation_loss=best_val_loss,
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
        encoder_header=train_data.header,
        validation_loss=None if last_val is None else last_val["val_loss"],
    )
    print(json.dumps({
        "event": "complete",
        "successful_steps": successful_steps,
        "best_validation_loss": best_val_loss,
    }, sort_keys=True), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return train(argv)


if __name__ == "__main__":
    raise SystemExit(main())
