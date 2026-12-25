from __future__ import annotations

import pytest
import torch

from brainlab.model.gpt import TransformerLM
from brainlab.model.multimodal import BrainMultimodalLM, ModalityResampler
from brainlab.model.reasoning import ReasoningMode, resolve_reasoning_budget
from brainlab.train.multimodal import (
    MultimodalBatch,
    build_adapter_optimizer,
    multimodal_train_step,
)


def test_embedding_forward_matches_token_id_forward(smoke_spec) -> None:
    torch.manual_seed(4)
    model = TransformerLM(smoke_spec).eval()
    ids = torch.randint(0, smoke_spec.vocab_size, (2, 7))
    with torch.no_grad():
        expected = model(ids)
        actual = model.forward_embeddings(model.token_emb(ids))
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_modality_resampler_compresses_features_and_honours_padding_mask() -> None:
    torch.manual_seed(3)
    adapter = ModalityResampler(feature_dim=24, d_model=64, num_tokens=5, num_heads=4)
    features = torch.randn(2, 11, 24)
    mask = torch.tensor([[True] * 8 + [False] * 3, [True] * 11])
    output = adapter(features, mask)
    assert output.shape == (2, 5, 64)
    with pytest.raises(ValueError, match="at least one valid"):
        adapter(features, torch.zeros(2, 11, dtype=torch.bool))


def test_multimodal_prefix_training_masks_media_targets_and_updates_adapters(smoke_spec) -> None:
    torch.manual_seed(8)
    backbone = TransformerLM(smoke_spec)
    model = BrainMultimodalLM(
        backbone,
        vision_feature_dim=24,
        audio_feature_dim=16,
        media_tokens=3,
        adapter_heads=4,
    )
    model.freeze_backbone()
    model.train()
    ids = torch.randint(0, smoke_spec.vocab_size, (2, 7))
    targets = torch.randint(0, smoke_spec.vocab_size, (2, 7))
    image = torch.randn(2, 9, 24)
    audio = torch.randn(2, 13, 16)
    before = model.vision_adapter.input_projection.weight.detach().clone()
    logits, loss = model(ids, targets, image_features=image, audio_features=audio)
    assert logits.shape == (2, 13, smoke_spec.vocab_size)
    assert loss.isfinite()
    loss.backward()
    assert model.backbone.token_emb.weight.grad is None
    assert model.vision_adapter.input_projection.weight.grad is not None
    assert model.audio_adapter.input_projection.weight.grad is not None
    with torch.no_grad():
        model.vision_adapter.input_projection.weight.add_(
            -1e-3 * model.vision_adapter.input_projection.weight.grad
        )
    assert not torch.equal(before, model.vision_adapter.input_projection.weight)


def test_multimodal_train_step_updates_only_trainable_adapter_parameters(smoke_spec) -> None:
    torch.manual_seed(9)
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    model.freeze_backbone()
    optimizer = build_adapter_optimizer(model, learning_rate=1e-3)
    ids = torch.randint(0, smoke_spec.vocab_size, (2, 5))
    targets = torch.randint(0, smoke_spec.vocab_size, (2, 5))
    batch = MultimodalBatch(ids, targets, image_features=torch.randn(2, 6, 12))
    before = model.vision_adapter.input_projection.weight.detach().clone()
    result = multimodal_train_step(model, batch, optimizer)
    assert not result.skipped and result.grad_norm > 0
    assert not torch.equal(before, model.vision_adapter.input_projection.weight)
    assert all(parameter.grad is None for parameter in model.backbone.parameters())


def test_multimodal_forward_rejects_unconfigured_or_overlong_media(smoke_spec) -> None:
    model = BrainMultimodalLM(TransformerLM(smoke_spec), media_tokens=8, adapter_heads=4)
    ids = torch.randint(0, smoke_spec.vocab_size, (1, smoke_spec.context_len - 4))
    with pytest.raises(ValueError, match="no vision adapter"):
        model(ids, image_features=torch.randn(1, 5, 12))
    configured = BrainMultimodalLM(
        TransformerLM(smoke_spec), vision_feature_dim=12, media_tokens=8, adapter_heads=4
    )
    with pytest.raises(ValueError, match="exceeding context_len"):
        configured(ids, image_features=torch.randn(1, 5, 12))


@pytest.mark.parametrize(
    ("mode", "difficulty", "expected"),
    [
        ("fast", None, ReasoningMode.FAST),
        ("think", None, ReasoningMode.THINK),
        ("deep", None, ReasoningMode.DEEP),
        ("auto", 0.1, ReasoningMode.FAST),
        ("auto", 0.5, ReasoningMode.THINK),
        ("auto", 0.9, ReasoningMode.DEEP),
    ],
)
def test_reasoning_budget_modes_are_explicit_and_bounded(mode, difficulty, expected) -> None:
    budget = resolve_reasoning_budget(mode, difficulty_score=difficulty)
    assert budget.mode is expected
    assert budget.max_thought_tokens in {0, 128, 512}
    assert budget.max_answer_tokens in {256, 512, 1024}


def test_auto_reasoning_requires_a_calibrated_difficulty_score() -> None:
    with pytest.raises(ValueError, match="difficulty_score"):
        resolve_reasoning_budget("auto")
    with pytest.raises(ValueError, match="between 0 and 1"):
        resolve_reasoning_budget("auto", difficulty_score=1.5)
