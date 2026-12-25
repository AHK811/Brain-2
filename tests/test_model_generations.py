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
