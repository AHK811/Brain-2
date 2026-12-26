from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from brainlab.export.to_safetensors import load_metadata, load_model, save_model, validate_names
from brainlab.model.gpt import TransformerLM
from brainlab.spec.config import load_model_spec

ACTIVE_SPEC = load_model_spec()
D_MODEL = ACTIVE_SPEC.d_model
N_LAYER = ACTIVE_SPEC.n_layers
N_HEAD = ACTIVE_SPEC.n_heads
N_KV_HEAD = ACTIVE_SPEC.n_kv_heads
HEAD_DIM = ACTIVE_SPEC.head_dim
Q_DIM = ACTIVE_SPEC.q_dim
QKV_OUT = ACTIVE_SPEC.qkv_out
HIDDEN = ACTIVE_SPEC.mlp_hidden
VOCAB = ACTIVE_SPEC.vocab_size
CONTEXT = ACTIVE_SPEC.context_len
N_EXPERT = ACTIVE_SPEC.n_experts
PARAM_TOTAL = ACTIVE_SPEC.param_count
MODEL_NAME = ACTIVE_SPEC.name
METADATA_KEYS = {
    "brainlab.spec_version",
    "brainlab.name",
    "brainlab.config_json",
    "brainlab.param_count",
    "brainlab.source",
    "brainlab.producer_versions",
}


def spec_table() -> dict[str, tuple[int, ...]]:
    return ACTIVE_SPEC.tensor_shapes()


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> tuple[Path, dict[str, torch.Tensor], dict[str, str]]:
    spec = load_model_spec()
    torch.manual_seed(0)
    model = TransformerLM(spec).eval()
    path = tmp_path_factory.mktemp("weights") / f"{MODEL_NAME}.safetensors"
    save_model(model, path, dtype=torch.float32)
    return path, load_file(str(path)), load_metadata(path)


def test_hardcoded_spec_table_matches_the_loaded_checkpoint(exported) -> None:
    _, tensors, _ = exported
    expected = spec_table()
    assert set(tensors) == set(expected), (
        f"only_in_checkpoint={sorted(set(tensors) - set(expected))[:4]} "
        f"only_in_spec={sorted(set(expected) - set(tensors))[:4]}"
    )
    for name, shape in expected.items():
        assert tuple(tensors[name].shape) == shape, f"{name} is {tuple(tensors[name].shape)}, spec says {shape}"


def test_parameter_count_is_exactly_the_declared_total(exported) -> None:
    _, tensors, meta = exported
    total = sum(int(t.numel()) for t in tensors.values())
    assert total == PARAM_TOTAL, f"tensor sum is {total}, spec/weights_format.md says {PARAM_TOTAL}"
    assert meta["brainlab.param_count"] == str(PARAM_TOTAL)
    assert int(json.loads(meta["brainlab.config_json"])["d_model"]) == D_MODEL


def test_no_biases_and_every_two_dimensional_tensor_is_out_by_in(exported) -> None:
    _, tensors, _ = exported
    table = spec_table()
    for name, tensor in tensors.items():
        assert tensor.ndim in (1, 2), f"{name} has {tensor.ndim} dimensions; the format allows only 1-D norms and 2-D matrices"
        if tensor.ndim == 1:
            assert name.endswith("_norm.weight"), f"{name} is a 1-D tensor that is not a norm weight"
        assert tuple(tensor.shape) == table[name], f"{name} is {tuple(tensor.shape)}, spec says {table[name]}"
    assert not [name for name in tensors if name.endswith(".bias")], "biases are not allowed anywhere"


def test_grouped_query_layout_is_asymmetric(exported) -> None:
    _, tensors, meta = exported
    config = json.loads(meta["brainlab.config_json"])
    assert config["n_heads"] == N_HEAD and config["n_kv_heads"] == N_KV_HEAD
    qkv = tensors["layers.0.attn_qkv.weight"]
    assert tuple(qkv.shape) == (QKV_OUT, D_MODEL), "qkv rows are q heads plus two kv heads, not three q heads"
    assert QKV_OUT != 3 * D_MODEL, "a symmetric 3d qkv row count means the v2 format regressed to v1"
    assert tuple(tensors["layers.0.attn_proj.weight"].shape) == (D_MODEL, Q_DIM)


def test_embeddings_are_untied(exported) -> None:
    path, tensors, _ = exported
    assert "lm_head.weight" in tensors, "spec_version 2 ships an untied output head"
    assert not torch.equal(tensors["lm_head.weight"], tensors["token_emb.weight"])
    model = load_model(path, device="cpu")
    assert model.lm_head.weight.data_ptr() != model.token_emb.weight.data_ptr()
    logits = model(torch.randint(0, VOCAB, (1, 4)))
    assert logits.shape[-1] == VOCAB


def test_metadata_contains_exactly_the_required_keys(exported) -> None:
    _, _, meta = exported
    assert set(meta) == METADATA_KEYS, f"metadata keys drifted: {sorted(set(meta) ^ METADATA_KEYS)}"
    producers = json.loads(meta["brainlab.producer_versions"])
    assert set(producers) == {"torch", "safetensors"}
    assert meta["brainlab.name"] == MODEL_NAME
    assert meta["brainlab.spec_version"] == "2"
    assert meta["brainlab.source"] == "python/brainlab/export/to_safetensors.py"


def test_config_json_round_trips_to_the_same_model(exported) -> None:
    path, _, meta = exported
    from brainlab.spec.config import spec_from_metadata

    rebuilt = spec_from_metadata(meta)
    assert rebuilt.to_dict() == json.loads(meta["brainlab.config_json"])
    assert rebuilt.context_len == CONTEXT and rebuilt.n_heads == N_HEAD and rebuilt.head_dim == HEAD_DIM
    assert rebuilt.n_kv_heads == N_KV_HEAD and rebuilt.n_experts == N_EXPERT
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata() is not None
    model = load_model(path, device="cpu")
    assert model.spec.to_dict() == rebuilt.to_dict()


def test_loader_rejects_a_param_count_that_disagrees_with_the_shapes(exported) -> None:
    path, tensors, _ = exported
    spec = load_model_spec()
    trimmed = dict(tensors)
    trimmed["token_emb.weight"] = trimmed["token_emb.weight"][: VOCAB - 1]
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_names(trimmed, spec)
    renamed = dict(tensors)
    renamed["layers.0.mlp_gate.weight"] = renamed.pop("layers.0.experts.0.mlp_gate.weight")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        validate_names(renamed, spec)
    short = dict(tensors)
    short["final_norm.weight"] = torch.ones(D_MODEL - 1)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_names(short, spec)
    symmetric = dict(tensors)
    symmetric["layers.0.attn_qkv.weight"] = torch.zeros(3 * D_MODEL, D_MODEL)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_names(symmetric, spec)


def test_export_round_trips_every_tensor_by_name(exported) -> None:
    path, tensors, _ = exported
    model = load_model(path, device="cpu")
    again = load_file(str(save_model(model, path.with_name("again.safetensors"), dtype=torch.float32)))
    assert set(again) == set(spec_table())
    changed = [name for name, tensor in tensors.items() if not torch.equal(again[name], tensor)]
    assert not changed, f"re-exporting a loaded checkpoint changed {changed[:4]}"


def test_f16_export_keeps_names_shapes_and_stays_representable(tmp_path: Path) -> None:
    # The full Brain-2 checkpoint is covered by the FP32 export fixture. Keep this
    # dtype-conversion test compact so CI does not write another 1.2 GB checkpoint.
    from dataclasses import replace

    base = load_model_spec()
    compact = replace(
        base,
        name="brainlab-format-test",
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        vocab_size=512,
        context_len=128,
        mlp_hidden=128,
        n_experts=4,
        experts_per_token=2,
        residual_scale_layers=2,
        param_budget=1,
        param_tolerance=1.0,
    )
    spec = replace(compact, param_budget=compact.param_count, param_tolerance=0.0)
    spec.validate()
    torch.manual_seed(0)
    model = TransformerLM(spec).eval()
    path = tmp_path / "brainlab-format-test-f16.safetensors"
    save_model(model, path, dtype=torch.float16)
    half = load_file(str(path))
    assert set(half) == set(spec.tensor_shapes())
    for name, tensor in half.items():
        assert tensor.dtype == torch.float16
        assert tuple(tensor.shape) == spec.tensor_shapes()[name]
        assert torch.equal(tensor.float().half(), tensor)


def test_rope_tables_are_not_stored_in_the_checkpoint(exported) -> None:
    _, tensors, _ = exported
    forbidden = [name for name in tensors if "rope" in name or "cos" in name or "sin" in name]
    assert not forbidden, f"derived tensors must not be checkpointed: {forbidden}"
