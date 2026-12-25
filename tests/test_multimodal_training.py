from __future__ import annotations

import math

import pytest
import torch

from brainlab.model.gpt import TransformerLM
from brainlab.model.multimodal import BrainMultimodalLM
from brainlab.train.multimodal import (
    MultimodalBatch,
    build_adapter_optimizer,
    evaluate,
    _finite_metric,
    _save_adapter,
    multimodal_train_step,
    parse_args,
    prepare_output_directory,
)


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


def test_training_cli_exposes_validation_and_schedule_controls() -> None:
    args = parse_args([
        "--base-model", "base.safetensors",
        "--data-root", "dataset",
        "--out", "run",
        "--steps", "10",
        "--device", "cpu",
    ])
    assert args.steps == 10
    assert args.batch_size == 1
    assert args.eval_every == 100
    assert args.warmup_steps == 50
    assert args.device == "cpu"


def test_validation_reports_weighted_loss_and_restores_train_mode(smoke_spec) -> None:
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    raw = {
        "input_ids": torch.randint(0, smoke_spec.vocab_size, (2, 5)),
        "targets": torch.randint(0, smoke_spec.vocab_size, (2, 5)),
        "loss_weights": torch.ones(2, 5),
        "image_features": torch.randn(2, 7, 12),
        "image_mask": torch.ones(2, 7, dtype=torch.bool),
    }

    class OneBatch:
        def __iter__(self):
            yield raw

    result = evaluate(model, OneBatch(), device=torch.device("cpu"), max_batches=1)
    assert math.isfinite(result["val_loss"])
    assert result["val_tokens"] == 10.0
    assert result["val_batches"] == 1.0
    assert model.training


def test_validation_rejects_batches_without_labelled_tokens(smoke_spec) -> None:
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    raw = {
        "input_ids": torch.ones((1, 3), dtype=torch.long),
        "targets": torch.full((1, 3), -1, dtype=torch.long),
        "loss_weights": torch.zeros((1, 3)),
        "image_features": torch.randn(1, 4, 12),
        "image_mask": torch.ones(1, 4, dtype=torch.bool),
    }

    class OneBatch:
        def __iter__(self):
            yield raw

    with pytest.raises(RuntimeError, match="no labelled tokens"):
        evaluate(model, OneBatch(), device=torch.device("cpu"), max_batches=1)



def test_training_output_directory_refuses_overwrite(tmp_path) -> None:
    destination = tmp_path / "new-run"
    assert prepare_output_directory(destination) == destination
    assert destination.is_dir()
    marker = destination / "train_log.jsonl"
    marker.write_text("existing run", encoding="utf-8")
    with pytest.raises(FileExistsError, match="resume is not implemented"):
        prepare_output_directory(destination)
    assert marker.read_text(encoding="utf-8") == "existing run"


def test_training_output_path_rejects_existing_file(tmp_path) -> None:
    destination = tmp_path / "not-a-directory"
    destination.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not a directory"):
        prepare_output_directory(destination)
    assert destination.read_text(encoding="utf-8") == "preserve"



def test_nonfinite_step_metrics_are_serializable() -> None:
    import json

    result = {
        "loss": _finite_metric(float("nan")),
        "grad_norm": _finite_metric(float("inf")),
    }
    assert result == {"loss": None, "grad_norm": None}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_validation_rejects_nonfinite_loss_and_restores_mode(smoke_spec) -> None:
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    model.train()
    model.forward = lambda *args, **kwargs: (
        torch.zeros((1, 1, smoke_spec.vocab_size)),
        torch.tensor(float("nan")),
    )
    raw = {
        "input_ids": torch.ones((1, 1), dtype=torch.long),
        "targets": torch.ones((1, 1), dtype=torch.long),
        "loss_weights": torch.ones((1, 1)),
        "image_features": torch.randn(1, 2, 12),
        "image_mask": torch.ones((1, 2), dtype=torch.bool),
    }

    class OneBatch:
        def __iter__(self):
            yield raw

    with pytest.raises(RuntimeError, match="non-finite loss"):
        evaluate(model, OneBatch(), device=torch.device("cpu"), max_batches=1)
    assert model.training


def test_evaluate_does_not_silently_cap_perplexity(smoke_spec) -> None:
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    model.forward = lambda *args, **kwargs: (
        torch.zeros((1, 1, smoke_spec.vocab_size)),
        torch.tensor(25.0),
    )
    raw = {
        "input_ids": torch.ones((1, 1), dtype=torch.long),
        "targets": torch.ones((1, 1), dtype=torch.long),
        "loss_weights": torch.ones((1, 1)),
        "image_features": torch.randn(1, 2, 12),
        "image_mask": torch.ones((1, 2), dtype=torch.bool),
    }

    class OneBatch:
        def __iter__(self):
            yield raw

    result = evaluate(model, OneBatch(), device=torch.device("cpu"), max_batches=1)
    assert result["val_loss"] == 25.0
    assert result["val_ppl"] == pytest.approx(math.exp(25.0))


def test_adapter_save_binds_encoder_and_attention_metadata(smoke_spec, tmp_path) -> None:
    from brainlab.model.multimodal import load_multimodal_adapter

    source = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    source.freeze_backbone()
    path = tmp_path / "adapter.safetensors"
    _save_adapter(
        source,
        path,
        step=5,
        base_sha256="a" * 64,
        data_sha256="b" * 64,
        media_tokens=2,
        vision_feature_dim=12,
        audio_feature_dim=None,
        encoder_header={"vision_model": "fixture/siglip", "audio_model": None},
        validation_loss=1.25,
    )
    target = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    metadata = load_multimodal_adapter(
        target,
        path,
        expected_base_sha256="a" * 64,
        expected_vision_encoder="fixture/siglip",
    )
    assert metadata["brainlab.adapter_format"] == "brainlab-multimodal-adapter-v2"
    assert metadata["brainlab.adapter_heads"] == "4"
    assert metadata["brainlab.vision_encoder"] == "fixture/siglip"
    assert metadata["brainlab.backbone_frozen"] == "true"


def test_adapter_save_refuses_unfrozen_backbone(smoke_spec, tmp_path) -> None:
    import pytest

    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    with pytest.raises(ValueError, match="requires a frozen language backbone"):
        _save_adapter(
            model,
            tmp_path / "adapter.safetensors",
            step=1,
            base_sha256="a" * 64,
            data_sha256="b" * 64,
            media_tokens=2,
            vision_feature_dim=12,
            audio_feature_dim=None,
            encoder_header={"vision_model": "fixture/siglip", "audio_model": None},
        )


def test_empty_supervision_skips_without_applying_adamw_decay(smoke_spec) -> None:
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=2,
        adapter_heads=4,
    )
    model.freeze_backbone()
    optimizer = build_adapter_optimizer(model, learning_rate=1e-3, weight_decay=0.5)
    before = model.vision_adapter.input_projection.weight.detach().clone()
    batch = MultimodalBatch(
        input_ids=torch.randint(0, smoke_spec.vocab_size, (1, 4)),
        targets=torch.full((1, 4), -1, dtype=torch.long),
        image_features=torch.randn(1, 5, 12),
        loss_weights=torch.zeros(1, 4),
    )
    result = multimodal_train_step(model, batch, optimizer)
    assert result.skipped
    assert result.reason == "no supervised tokens"
    assert torch.equal(before, model.vision_adapter.input_projection.weight)
