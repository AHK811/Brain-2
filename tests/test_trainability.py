from __future__ import annotations

import pytest
import torch

from brainlab.model.gpt import TransformerLM
from brainlab.train.optimizer import Adam, Muon, RMSprop, SGD, build_optimizers
from brainlab.train.trainability import configure_trainable_parameters


def test_trainable_prefixes_select_and_freeze_parameters(smoke_spec) -> None:
    model = TransformerLM(smoke_spec)
    report = configure_trainable_parameters(model, trainable_prefixes=["blocks.0.attn"])
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith("blocks.0.attn.") for name in trainable)
    assert report["frozen_parameters"] > 0


def test_unknown_or_empty_parameter_selection_fails_closed(smoke_spec) -> None:
    model = TransformerLM(smoke_spec)
    with pytest.raises(ValueError, match="matched no"):
        configure_trainable_parameters(model, trainable_prefixes=["missing.module"])
    with pytest.raises(ValueError, match="froze the entire"):
        configure_trainable_parameters(
            model, trainable_prefixes=["token_emb"], freeze_prefixes=["token_emb"]
        )


def test_muon_supports_partial_unfreeze_with_empty_optimizer_groups(smoke_spec) -> None:
    model = TransformerLM(smoke_spec)
    configure_trainable_parameters(model, trainable_prefixes=["blocks.0.attn"])
    optimizers = build_optimizers(model, mode="muon")
    assert len(optimizers) == 1 and isinstance(optimizers[0], Muon)
    optimized = {id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.parameters() if p.requires_grad}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("adamw", torch.optim.AdamW), ("adam", Adam), ("sgd", SGD), ("rmsprop", RMSprop)],
)
def test_adaptive_and_classical_optimizer_baselines_cover_trainable_parameters(
    smoke_spec, mode, expected
) -> None:
    model = TransformerLM(smoke_spec)
    optimizers = build_optimizers(model, mode=mode)
    assert len(optimizers) == 1 and isinstance(optimizers[0], expected)
    optimized = {id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.parameters() if p.requires_grad}


def test_muon_reference_mode_keeps_both_parameter_families(smoke_spec) -> None:
    model = TransformerLM(smoke_spec)
    optimizers = build_optimizers(model, mode="muon")
    assert any(isinstance(opt, Muon) for opt in optimizers)
    assert any(isinstance(opt, torch.optim.AdamW) for opt in optimizers)
    optimized = {id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.parameters() if p.requires_grad}
