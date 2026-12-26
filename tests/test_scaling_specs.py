from __future__ import annotations

import tomllib
from pathlib import Path

from brainlab.spec.config import ModelSpec


ROOT = Path(__file__).resolve().parents[1]


def _load_experiment(name: str) -> ModelSpec:
    path = ROOT / "spec" / "experiments" / name
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    spec = ModelSpec.from_dict(raw["model"])
    spec.validate()
    return spec


def _load_generation(name: str) -> ModelSpec:
    path = ROOT / "spec" / "generations" / name
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    spec = ModelSpec.from_dict(raw["model"])
    spec.validate()
    return spec


def test_dense_30b_target_uses_full_dense_mlp_and_expanded_gqa() -> None:
    spec = _load_experiment("brain2_dense_30b.toml")
    assert spec.n_experts == 1
    assert spec.n_heads == 48
    assert spec.n_kv_heads == 8
    assert spec.head_dim == 128
    assert spec.param_count == 30_017_427_456
    assert spec.param_count == spec.param_budget


def test_dense_70b_target_uses_full_dense_mlp_and_expanded_gqa() -> None:
    spec = _load_experiment("brain2_dense_70b.toml")
    assert spec.n_experts == 1
    assert spec.n_heads == 64
    assert spec.n_kv_heads == 8
    assert spec.head_dim == 128
    assert spec.param_count == 70_600_105_984
    assert spec.param_count == spec.param_budget


def test_active_725m_generation_and_frozen_640m_generation_are_distinct() -> None:
    with (ROOT / "spec" / "model_config.toml").open("rb") as handle:
        raw = tomllib.load(handle)
    generation = raw["generation"]
    active = ModelSpec.from_dict(raw["model"])
    active.validate()

    assert generation["active"] == "brain2_moe_725m_h48_ctx8k_vocab64k"
    assert "spec/generations/brain2_moe_640m.toml" in generation["frozen"]
    assert active.name == "brainlab-moe-725m-h48-8k-64k"
    assert active.n_heads == 48
    assert active.n_kv_heads == 12
    assert active.head_dim == 32
    assert active.vocab_size == 65_536
    assert active.context_len == 8_192
    assert active.param_count == 725_779_456

    archived = _load_generation("brain2_moe_640m.toml")
    assert archived.name == "brainlab-moe-640m"
    assert archived.n_heads == 16
    assert archived.n_kv_heads == 4
    assert archived.head_dim == 64
    assert archived.vocab_size == 32_768
    assert archived.context_len == 4_096
    assert archived.param_count == 637_699_072
