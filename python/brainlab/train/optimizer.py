from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.optim import Adam, AdamW, RMSprop, SGD
from torch.optim.optimizer import Optimizer

from brainlab.model.gpt import TransformerLM

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def zeropower_newton_schulz(matrix: Tensor, steps: int = 5) -> Tensor:
    if matrix.ndim != 2:
        raise ValueError(f"newton-schulz needs a matrix, got ndim {matrix.ndim}")
    a, b, c = NS_COEFFICIENTS
    x = matrix.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.mT
    return x


class Muon(Optimizer):
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.02,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
        nesterov: bool = True,
    ) -> None:
        if lr <= 0 or ns_steps < 1:
            raise ValueError("lr must be positive and ns_steps at least 1")
        super().__init__(
            params,
            defaults={"lr": lr, "momentum": momentum, "ns_steps": ns_steps, "weight_decay": weight_decay, "nesterov": nesterov},
        )
        self.nonfinite_updates = torch.zeros((), dtype=torch.int32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise ValueError(f"Muon only handles matrices, got ndim {grad.ndim}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buffer = state["momentum_buffer"]
                buffer.mul_(group["momentum"]).add_(grad)
                direction = torch.add(grad, buffer, alpha=group["momentum"]) if group["nesterov"] else buffer
                update = zeropower_newton_schulz(direction, group["ns_steps"])
                finite = torch.isfinite(update).all()
                if self.nonfinite_updates.device != p.device:
                    self.nonfinite_updates = self.nonfinite_updates.to(p.device)
                self.nonfinite_updates += (~finite).to(torch.int32)
                buffer.copy_(torch.where(finite, buffer, torch.zeros_like(buffer)))
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                lr = group["lr"]
                one = torch.ones((), device=p.device, dtype=p.dtype)
                p.mul_(torch.where(finite, one - lr * group["weight_decay"], one))
                p.add_(torch.where(finite, update, torch.zeros_like(update)).reshape(p.shape), alpha=-lr * scale)
        return loss

    def skipped_updates(self) -> int:
        return int(self.nonfinite_updates)


def split_params(model: TransformerLM) -> dict[str, list[tuple[str, Tensor]]]:
    groups: dict[str, list[tuple[str, Tensor]]] = {"matrix": [], "embedding": [], "router": [], "norm": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 2 and name.endswith("mlp.router.weight"):
            groups["router"].append((name, param))
        elif param.ndim >= 2 and name.startswith("blocks."):
            groups["matrix"].append((name, param))
        elif param.ndim >= 2:
            groups["embedding"].append((name, param))
        elif param.ndim == 1:
            groups["norm"].append((name, param))
        else:
            raise ValueError(f"{name}: scalar parameters are not supported by this spec")
    assigned = [id(param) for bucket in groups.values() for _, param in bucket]
    trainable = sum(1 for param in model.parameters() if param.requires_grad)
    if len(assigned) != trainable or len(set(assigned)) != trainable:
        raise ValueError(
            f"the parameter split covers {len(set(assigned))} distinct of {trainable} trainable parameters"
        )
    return groups


def build_optimizers(
    model: TransformerLM,
    mode: str = "muon",
    muon: dict[str, Any] | None = None,
    adamw: dict[str, Any] | None = None,
    adam: dict[str, Any] | None = None,
    sgd: dict[str, Any] | None = None,
    rmsprop: dict[str, Any] | None = None,
) -> list[Optimizer]:
    muon_cfg: dict[str, Any] = {"lr": 0.02, "momentum": 0.95, "ns_steps": 5, "weight_decay": 0.1}
    adamw_cfg: dict[str, Any] = {"lr": 3e-4, "betas": (0.9, 0.95), "weight_decay": 0.1, "eps": 1e-8}
    adam_cfg: dict[str, Any] = {"lr": 3e-4, "betas": (0.9, 0.95), "weight_decay": 0.0, "eps": 1e-8}
    sgd_cfg: dict[str, Any] = {"lr": 1e-2, "momentum": 0.9, "weight_decay": 0.0, "nesterov": False}
    rmsprop_cfg: dict[str, Any] = {"lr": 1e-4, "alpha": 0.99, "momentum": 0.0, "weight_decay": 0.0, "eps": 1e-8}
    for target, supplied in (
        (muon_cfg, muon), (adamw_cfg, adamw), (adam_cfg, adam), (sgd_cfg, sgd), (rmsprop_cfg, rmsprop)
    ):
        target.update(supplied or {})

    groups = split_params(model)
    matrix = [p for _, p in groups["matrix"]]
    embedding = [p for _, p in groups["embedding"]]
    router = [p for _, p in groups["router"]]
    norms = [p for _, p in groups["norm"]]
    decayed = embedding + router + matrix
    optims: list[Optimizer] = []

    def common_groups(weight_decay: float) -> list[dict[str, Any]]:
        return [
            {"params": decayed, "weight_decay": weight_decay},
            {"params": norms, "weight_decay": 0.0},
        ]

    if mode == "muon":
        if matrix:
            optims.append(Muon(
                matrix, lr=muon_cfg["lr"], momentum=muon_cfg["momentum"],
                ns_steps=muon_cfg["ns_steps"], weight_decay=muon_cfg["weight_decay"],
            ))
        remaining = embedding + router + norms
        if remaining:
            optims.append(AdamW(
                [
                    {"params": embedding, "weight_decay": adamw_cfg["weight_decay"]},
                    {"params": router, "weight_decay": adamw_cfg["weight_decay"]},
                    {"params": norms, "weight_decay": 0.0},
                ],
                lr=adamw_cfg["lr"], betas=tuple(adamw_cfg["betas"]), eps=adamw_cfg["eps"],
            ))
    elif mode == "adamw":
        if decayed or norms:
            optims.append(AdamW(
                common_groups(adamw_cfg["weight_decay"]),
                lr=adamw_cfg["lr"], betas=tuple(adamw_cfg["betas"]), eps=adamw_cfg["eps"],
            ))
    elif mode == "adam":
        if decayed or norms:
            optims.append(Adam(
                common_groups(adam_cfg["weight_decay"]),
                lr=adam_cfg["lr"], betas=tuple(adam_cfg["betas"]), eps=adam_cfg["eps"],
            ))
    elif mode == "sgd":
        if decayed or norms:
            optims.append(SGD(
                common_groups(sgd_cfg["weight_decay"]),
                lr=sgd_cfg["lr"], momentum=sgd_cfg["momentum"],
                nesterov=sgd_cfg["nesterov"],
            ))
    elif mode == "rmsprop":
        if decayed or norms:
            optims.append(RMSprop(
                common_groups(rmsprop_cfg["weight_decay"]),
                lr=rmsprop_cfg["lr"], alpha=rmsprop_cfg["alpha"],
                momentum=rmsprop_cfg["momentum"], eps=rmsprop_cfg["eps"],
            ))
    else:
        raise ValueError(f"unknown optimizer mode {mode!r}")

    if not optims:
        raise ValueError("no trainable parameters were assigned to an optimizer")
    return optims


def optimizers_state(optims: Sequence[Optimizer]) -> list[dict[str, Any]]:
    return [optim.state_dict() for optim in optims]


def load_optimizers_state(optims: Sequence[Optimizer], states: Sequence[dict[str, Any]]) -> None:
    if len(optims) != len(states):
        raise ValueError(f"{len(optims)} optimizers but {len(states)} saved states")
    for optim, state in zip(optims, states, strict=True):
        optim.load_state_dict(state)


def peak_lrs(optims: Sequence[Optimizer]) -> list[list[float]]:
    return [[float(group["lr"]) for group in optim.param_groups] for optim in optims]


def scale_lr(optims: Sequence[Optimizer], factor: float, peaks: Sequence[Sequence[float]]) -> dict[str, float]:
    if factor < 0:
        raise ValueError("lr factor must be non-negative")
    if len(peaks) != len(optims):
        raise ValueError(f"{len(peaks)} peak schedules for {len(optims)} optimizers")
    applied: dict[str, float] = {}
    for index, (optim, group_peaks) in enumerate(zip(optims, peaks, strict=True)):
        if len(group_peaks) != len(optim.param_groups):
            raise ValueError(f"optimizer {index} gained or lost a parameter group")
        for group, peak in zip(optim.param_groups, group_peaks, strict=True):
            group["lr"] = peak * factor
            applied[f"optim{index}"] = group["lr"]
    return applied
