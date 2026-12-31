from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import torch

from brainlab.model.gpt import TransformerLM
from brainlab.model.layers import SparseMoE, apply_rope
from brainlab.export.to_safetensors import to_module_names, to_weight_names, validate_names
from brainlab.spec.config import ModelSpec


def test_experimental_spec_has_consistent_parameter_accounting() -> None:
    path = Path(__file__).parents[1] / "spec" / "experiments" / "brain2_moe_1p35b_qknorm_shared.toml"
    with path.open("rb") as handle:
        spec = ModelSpec.from_dict(tomllib.load(handle)["model"])

    spec.validate()
    assert spec.param_count == 1_336_058_112
    assert spec.active_param_count == 510_304_512
    assert spec.forward_matmul_param_count == 426_352_640
    assert spec.n_heads * spec.head_dim == spec.d_model
    assert spec.n_kv_heads * spec.head_dim == 256


def test_shared_expert_is_always_added_to_two_routed_experts(smoke_spec) -> None:
    candidate = replace(smoke_spec, shared_expert=True, param_budget=0)
    candidate = replace(candidate, param_budget=candidate.param_count)
    model = TransformerLM(candidate).eval()
    moe = model.blocks[0].mlp
    assert isinstance(moe, SparseMoE)
    assert moe.shared_expert is not None

    x = torch.randn(2, 5, candidate.d_model)
    flat = x.reshape(-1, candidate.d_model)
    with torch.no_grad():
        output, _, _ = moe(x)
        scores = flat @ moe.router.weight.t()
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, : candidate.experts_per_token]
        weights = scores.gather(1, selected).softmax(dim=-1)
        expected = moe.shared_expert(flat)
        for slot in range(candidate.experts_per_token):
            for row in range(flat.shape[0]):
                expected[row] += weights[row, slot] * moe.experts[selected[row, slot]](flat[row : row + 1])[0]
    assert torch.allclose(output.reshape_as(expected), expected, atol=1e-5)


def test_qk_norm_is_applied_before_rope_and_cached_decode_matches(smoke_spec) -> None:
    candidate = replace(smoke_spec, qk_norm=True, param_budget=0)
    candidate = replace(candidate, param_budget=candidate.param_count)
    model = TransformerLM(candidate).eval()
    ids = torch.randint(0, candidate.vocab_size, (1, 7))
    with torch.no_grad():
        hidden = model.token_emb(ids)
        cos, sin = model.rope(ids.shape[1], hidden.device, hidden.dtype)
        block_input = model.blocks[0].attn_norm(hidden)
        produced, _ = model.blocks[0].attn(block_input, cos, sin)
        attn = model.blocks[0].attn
        batch, sequence, _ = block_input.shape
        q, k, v = attn.qkv(block_input).split((attn.q_dim, attn.kv_dim, attn.kv_dim), dim=-1)
        q = attn.q_norm(q.view(batch, sequence, attn.n_heads, attn.head_dim).transpose(1, 2))
        k = attn.k_norm(k.view(batch, sequence, attn.n_kv_heads, attn.head_dim).transpose(1, 2))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        v = v.view(batch, sequence, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        group = attn.n_heads // attn.n_kv_heads
        k = k.repeat_interleave(group, dim=1).float()
        v = v.repeat_interleave(group, dim=1).float()
        scores = q.float() @ k.transpose(-2, -1) * attn.scale
        causal = torch.ones(sequence, sequence, dtype=torch.bool).triu(1)
        probabilities = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
        expected = attn.proj((probabilities @ v).to(q.dtype).transpose(1, 2).reshape(batch, sequence, attn.q_dim))
        full = model(ids)
        prefix, cache = model.forward_cached(ids[:, :4])
        suffix, _ = model.forward_cached(ids[:, 4:], cache)

    assert torch.allclose(produced, expected, atol=1e-5, rtol=1e-5)
    assert torch.allclose(torch.cat((prefix, suffix), dim=1), full, atol=2e-4, rtol=2e-4)
    formatted = to_weight_names(model.state_dict())
    validate_names(formatted, candidate)
    restored = to_module_names(formatted)
    assert restored.keys() == model.state_dict().keys()
    assert all(torch.equal(restored[name], tensor) for name, tensor in model.state_dict().items())


def test_active_spec_keeps_legacy_architecture_unchanged() -> None:
    from brainlab.spec.config import load_model_spec

    active = load_model_spec()
    assert active.name == "brainlab-moe-725m-h48-8k-64k"
    assert active.n_heads == 48 and active.n_kv_heads == 12 and active.head_dim == 32
    assert not active.shared_expert and not active.qk_norm