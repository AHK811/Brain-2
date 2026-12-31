from __future__ import annotations

import dataclasses

import pytest
import torch

from brainlab.model.gpt import TransformerLM
from brainlab.spec.workloads import get


def test_looped_core_reuses_weights_and_accounts_for_repeated_compute(smoke_spec) -> None:
    spec = dataclasses.replace(smoke_spec, core_loops=2)
    spec.validate()
    model = TransformerLM(spec).eval()
    calls = [0] * spec.n_layers

    def count_call(index: int):
        def hook(_module, _inputs, _output) -> None:
            calls[index] += 1

        return hook

    handles = [block.register_forward_hook(count_call(index)) for index, block in enumerate(model.blocks)]
    ids = torch.randint(0, spec.vocab_size, (1, 7))
    try:
        with torch.no_grad():
            logits = model(ids)
    finally:
        for handle in handles:
            handle.remove()

    assert logits.shape == (1, 7, spec.vocab_size)
    assert calls == [spec.core_loops] * spec.n_layers
    assert model.num_params() == spec.param_count == smoke_spec.param_count
    assert spec.active_param_count == smoke_spec.active_param_count
    base_core_matmul = smoke_spec.forward_matmul_param_count - smoke_spec.vocab_size * smoke_spec.d_model
    looped_core_matmul = spec.forward_matmul_param_count - spec.vocab_size * spec.d_model
    assert looped_core_matmul == spec.core_loops * base_core_matmul

    workload = get("forward_fp32_1x512")
    base_flops = workload.with_model(smoke_spec).flops
    looped_flops = workload.with_model(spec).flops
    repeated_attention = (
        2.0 * smoke_spec.n_layers * smoke_spec.n_heads * smoke_spec.head_dim * 512 * 513
    )
    assert looped_flops == base_flops + 2 * base_core_matmul * 512 + repeated_attention


def test_looped_core_cached_decode_matches_full_forward(smoke_spec) -> None:
    spec = dataclasses.replace(smoke_spec, core_loops=2)
    model = TransformerLM(spec).eval()
    ids = torch.randint(0, spec.vocab_size, (1, 12))
    with torch.no_grad():
        full = model(ids)
        first, cache = model.forward_cached(ids[:, :5])
        rest, cache = model.forward_cached(ids[:, 5:], cache=cache)

    assert len(cache) == spec.n_layers * spec.core_loops
    assert all(k.shape[2] == ids.shape[1] for k, _ in cache)
    assert torch.allclose(torch.cat((first, rest), dim=1), full, atol=2e-4, rtol=2e-4)


def test_core_loop_count_is_bounded(smoke_spec) -> None:
    with pytest.raises(ValueError, match="core_loops"):
        dataclasses.replace(smoke_spec, core_loops=0).validate()
    with pytest.raises(ValueError, match="core_loops"):
        dataclasses.replace(smoke_spec, core_loops=5).validate()