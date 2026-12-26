from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _matches(name: str, prefixes: Sequence[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def configure_trainable_parameters(
    model: Any,
    *,
    trainable_prefixes: Sequence[str] | None = None,
    freeze_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Freeze/unfreeze parameters using exact module-name prefixes.

    If include prefixes are provided, everything else is frozen. Exclusions are
    applied last. Unknown prefixes and an empty trainable set fail closed.
    """
    include = tuple(dict.fromkeys(trainable_prefixes or ()))
    exclude = tuple(dict.fromkeys(freeze_prefixes or ()))
    if any(not isinstance(x, str) or not x.strip() for x in (*include, *exclude)):
        raise ValueError("parameter prefixes must be non-empty strings")
    named = list(model.named_parameters())
    names = [name for name, _ in named]
    for prefix in (*include, *exclude):
        if not any(name == prefix or name.startswith(prefix + ".") for name in names):
            raise ValueError(f"parameter prefix matched no model parameters: {prefix}")
    trainable, frozen = [], []
    for name, parameter in named:
        enabled = (not include or _matches(name, include)) and not _matches(name, exclude)
        parameter.requires_grad_(enabled)
        (trainable if enabled else frozen).append((name, parameter))
    if not trainable:
        raise ValueError("parameter selection froze the entire model")
    return {
        "trainable_names": [name for name, _ in trainable],
        "frozen_names": [name for name, _ in frozen],
        "trainable_tensors": len(trainable),
        "frozen_tensors": len(frozen),
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "frozen_parameters": sum(p.numel() for _, p in frozen),
        "include_prefixes": list(include),
        "freeze_prefixes": list(exclude),
    }
