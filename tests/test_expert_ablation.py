from __future__ import annotations

import pytest
import torch

from brainlab.model.gpt import TransformerLM
from brainlab.model.layers import SwiGLUMLP
from brainlab.spec.config import load_model_spec
from brainlab.train.train import parse_args, spec_with_expert_count


def test_training_cli_accepts_dense_expert_override() -> None:
    args = parse_args(["--n-experts", "1"])
    assert args.n_experts == 1


def test_dense_expert_override_builds_a_dense_mlp(smoke_spec) -> None:
    dense_spec = spec_with_expert_count(smoke_spec, 1)

    assert dense_spec.n_experts == 1
    assert dense_spec.experts_per_token == 1
    assert dense_spec.mlp_hidden == (
        smoke_spec.experts_per_token + int(smoke_spec.shared_expert)
    ) * smoke_spec.mlp_hidden
    assert dense_spec.router_aux_loss_coef == 0.0
    assert dense_spec.router_z_loss_coef == 0.0
    assert dense_spec.param_count == dense_spec.param_budget
    assert dense_spec.n_heads == smoke_spec.n_heads
    assert dense_spec.n_kv_heads == smoke_spec.n_kv_heads
    assert dense_spec.vocab_size == smoke_spec.vocab_size

    model = TransformerLM(dense_spec).eval()
    assert isinstance(model.blocks[0].mlp, SwiGLUMLP)
    input_ids = torch.zeros((1, 8), dtype=torch.long)
    logits = model(input_ids)
    assert logits.shape == (1, 8, dense_spec.vocab_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, dense_spec.vocab_size),
        torch.zeros(8, dtype=torch.long),
    )
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_active_dense_override_matches_moe_active_ffn_compute() -> None:
    moe_spec = load_model_spec()
    dense_spec = spec_with_expert_count(moe_spec, 1)

    assert dense_spec.mlp_hidden == moe_spec.experts_per_token * moe_spec.mlp_hidden
    assert dense_spec.active_param_count == moe_spec.active_param_count - (
        moe_spec.n_layers * moe_spec.n_experts * moe_spec.d_model
    )


def test_expert_override_rejects_unsupported_counts(smoke_spec) -> None:
    with pytest.raises(ValueError, match="n_experts"):
        spec_with_expert_count(smoke_spec, 3)