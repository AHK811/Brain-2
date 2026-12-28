from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from brainlab.spec.config import ModelSpec, load_model_spec, load_raw_config, repo_root


def spec_from(path: Path) -> ModelSpec:
    spec = ModelSpec.from_dict(tomllib.loads(path.read_text(encoding="utf-8"))["model"])
    spec.validate()
    return spec


@pytest.mark.parametrize(("file", "model_name", "params", "active"), (
    ("brain1_moe_105m.toml", "brainlab-moe-105m", 104_882_688, 71_852_544),
    ("brain2_moe_640m.toml", "brainlab-moe-640m", 637_699_072, 241_337_344),
))
def test_frozen_generation_specs_validate_to_their_declared_counts(
    file: str, model_name: str, params: int, active: int
) -> None:
    spec = spec_from(repo_root() / "spec" / "generations" / file)
    assert spec.name == model_name
    assert spec.param_count == params, "an archived generation must still compute its published size"
    assert spec.active_param_count == active, "top-k routing means stored and executed parameters differ"


def test_active_spec_is_the_declared_generation() -> None:
    active = load_raw_config()["generation"]["active"]
    path = repo_root() / "spec" / "generations" / f"{active}.toml"
    assert path.is_file(), f"generation {active!r} has no frozen spec file"
    assert spec_from(path).to_dict() == load_model_spec().to_dict(), (
        "the active spec drifted from the file that declares it active"
    )


def test_generations_differ_only_where_the_upgrade_promised() -> None:
    b1 = spec_from(repo_root() / "spec" / "generations" / "brain1_moe_105m.toml")
    b2 = spec_from(repo_root() / "spec" / "generations" / "brain2_moe_640m.toml")
    for field in ("d_model", "n_layers", "n_heads", "n_kv_heads", "n_experts", "param_budget", "init_std"):
        assert getattr(b1, field) != getattr(b2, field), f"{field} did not change between generations"
    for field in ("head_dim", "vocab_size", "mlp_hidden", "context_len", "experts_per_token",
                  "rms_norm_eps", "rope_theta", "qkv_fused", "tie_embeddings"):
        assert getattr(b1, field) == getattr(b2, field), f"{field} must stay invariant across the upgrade"


def test_active_model_uses_48_heads_8k_context_and_uint16_64k_vocab() -> None:
    spec = load_model_spec()
    assert (spec.n_heads, spec.n_kv_heads, spec.head_dim) == (48, 12, 32)
    assert spec.q_dim == 1536 and spec.q_dim != spec.d_model
    assert spec.context_len == 8192
    assert spec.vocab_size == 65536
    assert spec.param_count == 725_779_456
    assert spec.active_param_count == 329_417_728
    assert spec.forward_matmul_param_count == 262_275_072
    assert spec.vocab_size - 1 == 65535



def test_active_kv_cache_budget_is_threefold_the_archived_generation() -> None:
    active = load_model_spec()
    archived = spec_from(repo_root() / "spec" / "generations" / "brain2_moe_640m.toml")

    def cache_values(spec: ModelSpec) -> int:
        # One key and one value vector per layer and token.
        return 2 * spec.n_layers * spec.context_len * spec.kv_dim

    assert cache_values(archived) == 33_554_432
    assert cache_values(active) == 100_663_296
    assert cache_values(active) == 3 * cache_values(archived)
