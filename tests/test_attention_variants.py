from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from brainlab.spec.config import ModelSpec, load_model_spec, repo_root
from brainlab.spec.workloads import get


def variant_spec() -> ModelSpec:
    path = repo_root() / "spec" / "experiments" / "brain2_moe_640m_h32.toml"
    spec = ModelSpec.from_dict(tomllib.loads(path.read_text(encoding="utf-8"))["model"])
    spec.validate()
    return spec


def test_the_h32_experiment_is_indistinguishable_by_shape_counts_and_flops() -> None:
    base, variant = load_model_spec(), variant_spec()
    assert base.qkv_out == variant.qkv_out == 1536
    assert base.param_count == variant.param_count == 637_699_072
    assert base.forward_matmul_param_count == variant.forward_matmul_param_count
    assert base.kv_dim == variant.kv_dim == 256
    for key in ("forward_fp32_1x512", "forward_fp32_1x1024", "forward_fp32_4x1024"):
        assert get(key).with_model(base).flops == get(key).with_model(variant).flops
    assert (base.n_heads, base.n_kv_heads, base.head_dim) != (variant.n_heads, variant.n_kv_heads, variant.head_dim)


def test_only_the_head_layout_record_distinguishes_the_two() -> None:
    base, variant = load_model_spec(), variant_spec()
    label = lambda spec: f"{spec.n_heads}q/{spec.n_kv_heads}kv/hd{spec.head_dim}"
    assert label(base) == "16q/4kv/hd64"
    assert label(variant) == "32q/8kv/hd32"


def test_the_experiment_keeps_every_frozen_baseline_field(tmp_path: Path) -> None:
    base, variant = load_model_spec(), variant_spec()
    for field in ("name", "d_model", "n_layers", "vocab_size", "context_len", "mlp_hidden",
                  "n_experts", "experts_per_token", "rms_norm_eps", "rope_theta", "dropout",
                  "tie_embeddings", "qkv_fused", "init_std", "residual_scale_layers",
                  "param_budget", "param_tolerance", "router_aux_loss_coef"):
        observed = getattr(base, field) == getattr(variant, field)
        if field == "name":
            assert not observed, "an experiment must not claim the baseline identity"
        else:
            assert observed, f"{field} must stay equal to the frozen baseline"


@pytest.mark.parametrize("key", ["forward_fp32_1x512", "forward_fp32_4x1024"])
def test_forward_flops_follow_the_attention_sequence_length(key: str) -> None:
    spec = load_model_spec()
    workload = get(key).with_model(spec)
    batch, seq = workload.dims
    linear = 2.0 * spec.forward_matmul_param_count * seq * batch
    content = 2.0 * batch * spec.n_layers * spec.n_heads * spec.head_dim * seq * (seq + 1)
    assert workload.flops == linear + content
    assert workload.flops != 2.0 * spec.active_param_count * batch * seq, (
        "the embedding table is a gather, so active parameters cannot scale directly into FLOPs"
    )
