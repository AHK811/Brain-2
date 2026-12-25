from __future__ import annotations

import math

import torch

from brainlab.model.layers import CausalSelfAttention, rope_table


def test_gqa_head_diagnostics_return_finite_per_head_metrics() -> None:
    torch.manual_seed(12)
    attention = CausalSelfAttention(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        dropout=0.0,
    ).eval()
    values = torch.randn(2, 9, 64)
    cos, sin = rope_table(9, 16, 10000.0, values.device, values.dtype)
    metrics = attention.head_diagnostics(values, cos, sin)
    assert set(metrics) == {
        "attention_entropy",
        "head_value_rms",
        "projection_contribution_rms",
        "projection_contribution_share",
    }
    for value in metrics.values():
        assert value.shape == (4,)
        assert torch.isfinite(value).all()
    assert (metrics["attention_entropy"] >= 0).all()
    assert (metrics["attention_entropy"] <= math.log(9) + 1e-5).all()
    assert torch.allclose(
        metrics["projection_contribution_share"].sum(),
        torch.tensor(1.0),
        atol=1e-6,
    )
