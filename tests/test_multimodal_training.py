from __future__ import annotations

import torch

from brainlab.model.gpt import TransformerLM
from brainlab.model.multimodal import BrainMultimodalLM
from brainlab.train.multimodal import MultimodalBatch, build_adapter_optimizer, multimodal_train_step, parse_args


def test_adapter_train_step_updates_only_adapters(smoke_spec) -> None:
    torch.manual_seed(22)
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    model.freeze_backbone()
    optimizer = build_adapter_optimizer(model, learning_rate=1e-3)
    batch = MultimodalBatch(
        input_ids=torch.randint(0, smoke_spec.vocab_size, (2, 5)),
        targets=torch.randint(0, smoke_spec.vocab_size, (2, 5)),
        image_features=torch.randn(2, 7, 12),
    )
    before = model.vision_adapter.latents.detach().clone()
    result = multimodal_train_step(model, batch, optimizer)
    assert not result.skipped and result.grad_norm > 0
    assert not torch.equal(before, model.vision_adapter.latents)
    assert all(parameter.grad is None for parameter in model.backbone.parameters())


def test_training_cli_parses_required_artifacts_and_budget() -> None:
    args = parse_args([
        "--base-model", "base.safetensors",
        "--data-root", "dataset",
        "--out", "run",
        "--steps", "10",
        "--device", "cpu",
    ])
    assert args.steps == 10
    assert args.batch_size == 1
    assert args.device == "cpu"
