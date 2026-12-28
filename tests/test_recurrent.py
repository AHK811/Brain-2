from __future__ import annotations

import dataclasses

import pytest
import torch

from brainlab.model.recurrent import LoopedTransformerLM
from brainlab.spec.config import ModelSpec


def tiny_spec() -> ModelSpec:
    spec = ModelSpec(
        name="test-looped",
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        vocab_size=259,
        context_len=32,
        mlp_hidden=64,
        n_experts=1,
        experts_per_token=1,
        router_aux_loss_coef=0.0,
        router_z_loss_coef=0.0,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        dropout=0.0,
        tie_embeddings=False,
        qkv_fused=True,
        init_std=0.02,
        residual_scale_layers=4,
        param_budget=1,
        param_tolerance=1.0,
    )
    return dataclasses.replace(spec, param_budget=spec.param_count)


def test_recurrent_depth_and_parameter_sharing() -> None:
    model = LoopedTransformerLM(tiny_spec(), n_unique_cells=2)
    assert model.effective_depth == 4
    assert model.iterations_per_cell == 2
    assert len(model.cells) == 2
    assert model.num_params() == sum(p.numel() for p in model.parameters())


def test_forward_loss_and_gradients() -> None:
    model = LoopedTransformerLM(tiny_spec(), n_unique_cells=2)
    ids = torch.randint(0, model.spec.vocab_size, (2, 7))
    targets = torch.randint(0, model.spec.vocab_size, (2, 7))
    logits, loss = model(ids, targets)
    assert logits.shape == (2, 7, model.spec.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.cells[0].attn.qkv.weight.grad is not None
    assert model.loop_embeddings.grad is not None
    assert model.loop_gates.grad is not None


def test_cached_generation_matches_full_sequence() -> None:
    torch.manual_seed(7)
    model = LoopedTransformerLM(tiny_spec(), n_unique_cells=2).eval()
    ids = torch.randint(0, model.spec.vocab_size, (1, 9))
    full = model(ids)
    cache = None
    pieces = []
    for index in range(ids.shape[1]):
        logits, cache = model.forward_cached(ids[:, index:index + 1], cache)
        pieces.append(logits)
    incremental = torch.cat(pieces, dim=1)
    torch.testing.assert_close(incremental, full, rtol=2e-4, atol=2e-5)
    assert len(cache) == model.effective_depth


def test_invalid_cell_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        LoopedTransformerLM(tiny_spec(), n_unique_cells=3)


def test_gradient_checkpointed_forward_backpropagates() -> None:
    model = LoopedTransformerLM(
        tiny_spec(), n_unique_cells=2, gradient_checkpoint=True
    ).train()
    ids = torch.randint(0, model.spec.vocab_size, (1, 5))
    targets = torch.randint(0, model.spec.vocab_size, (1, 5))
    _logits, loss = model(ids, targets)
    loss.backward()
    assert model.cells[0].attn.qkv.weight.grad is not None


def test_cached_generation_rejects_malformed_and_mixed_dtype_caches() -> None:
    model = LoopedTransformerLM(tiny_spec(), n_unique_cells=2).eval()
    ids = torch.randint(0, model.spec.vocab_size, (1, 3))
    _logits, cache = model.forward_cached(ids[:, :1])

    malformed = list(cache)
    malformed[0] = (cache[0][0].squeeze(0), cache[0][1].squeeze(0))
    with pytest.raises(ValueError, match="B,H,T,D"):
        model.forward_cached(ids[:, 1:2], malformed)

    mixed_dtype = list(cache)
    mixed_dtype[-1] = (
        cache[-1][0].to(torch.float64),
        cache[-1][1].to(torch.float64),
    )
    with pytest.raises(ValueError, match="consistent"):
        model.forward_cached(ids[:, 1:2], mixed_dtype)


def test_empty_batch_and_invalid_gate_initialization_are_rejected() -> None:
    with pytest.raises(ValueError, match="loop_gate_init"):
        LoopedTransformerLM(tiny_spec(), n_unique_cells=2, loop_gate_init=100.0)
    model = LoopedTransformerLM(tiny_spec(), n_unique_cells=2)
    with pytest.raises(ValueError, match="B >= 1"):
        model(torch.empty((0, 4), dtype=torch.long))
