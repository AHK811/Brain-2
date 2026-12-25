from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW, Optimizer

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
) -> MultimodalStepResult:
    """Run one adapter/backbone step; media prefix positions receive no LM labels."""
    if grad_clip <= 0:
        raise ValueError("grad_clip must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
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
