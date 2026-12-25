from __future__ import annotations

import torch
from safetensors.torch import save_file

from brainlab.model.gpt import TransformerLM
from brainlab.model.multimodal import (
    BrainMultimodalLM,
    load_multimodal_adapter,
)


def test_media_conditioned_view_matches_direct_multimodal_forward(smoke_spec) -> None:
    torch.manual_seed(44)
    model = BrainMultimodalLM(
        TransformerLM(smoke_spec).eval(),
        vision_feature_dim=12,
        audio_feature_dim=9,
        media_tokens=3,
        adapter_heads=4,
    ).eval()
    ids = torch.randint(0, smoke_spec.vocab_size, (1, 5))
    image = torch.randn(1, 7, 12)
    audio = torch.randn(1, 11, 9)
    with torch.no_grad():
        direct = model(ids, image_features=image, audio_features=audio)
        view = model.condition_on_media(image_features=image, audio_features=audio)
        generated = view(ids)
    assert view.spec is smoke_spec
    assert torch.allclose(direct, generated, atol=1e-6, rtol=1e-6)


def test_adapter_loader_checks_base_hash_and_restores_adapter_weights(smoke_spec, tmp_path) -> None:
    torch.manual_seed(45)
    source = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=3,
        adapter_heads=4,
    )
    source.freeze_backbone()
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in source.state_dict().items()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    metadata = {
        "brainlab.adapter_format": "brainlab-multimodal-adapter-v2",
        "brainlab.base_model_sha256": "a" * 64,
        "brainlab.base_model_name": smoke_spec.name,
        "brainlab.dataset_manifest_sha256": "b" * 64,
        "brainlab.step": "10",
        "brainlab.media_tokens": "3",
        "brainlab.adapter_heads": "4",
        "brainlab.vision_feature_dim": "12",
        "brainlab.audio_feature_dim": "0",
        "brainlab.vision_encoder": "fixture/siglip",
        "brainlab.audio_encoder": "",
        "brainlab.backbone_frozen": "true",
    }
    path = tmp_path / "adapter.safetensors"
    save_file(state, str(path), metadata=metadata)
    target = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=3,
        adapter_heads=4,
    )
    with torch.no_grad():
        target.vision_adapter.latents.zero_()
    load_multimodal_adapter(
        target,
        path,
        expected_base_sha256="a" * 64,
        expected_vision_encoder="fixture/siglip",
    )
    assert torch.equal(target.vision_adapter.latents, source.vision_adapter.latents)
    try:
        load_multimodal_adapter(
            target,
            path,
            expected_base_sha256="c" * 64,
            expected_vision_encoder="fixture/siglip",
        )
    except ValueError as error:
        assert "different base-model" in str(error)
    else:
        raise AssertionError("adapter base hash mismatch must fail")


def test_adapter_loader_rejects_attention_head_mismatch(smoke_spec, tmp_path) -> None:
    import pytest

    source = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=3,
        adapter_heads=4,
    )
    source.freeze_backbone()
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in source.state_dict().items()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    metadata = {
        "brainlab.adapter_format": "brainlab-multimodal-adapter-v2",
        "brainlab.base_model_sha256": "a" * 64,
        "brainlab.base_model_name": smoke_spec.name,
        "brainlab.media_tokens": "3",
        "brainlab.adapter_heads": "4",
        "brainlab.vision_feature_dim": "12",
        "brainlab.audio_feature_dim": "0",
        "brainlab.vision_encoder": "fixture/siglip",
        "brainlab.audio_encoder": "",
        "brainlab.backbone_frozen": "true",
    }
    path = tmp_path / "adapter.safetensors"
    save_file(state, str(path), metadata=metadata)
    incompatible = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=3,
        adapter_heads=2,
    )
    with pytest.raises(ValueError, match="head-count mismatch"):
        load_multimodal_adapter(
            incompatible,
            path,
            expected_base_sha256="a" * 64,
            expected_vision_encoder="fixture/siglip",
        )


def test_adapter_loader_rejects_encoder_mismatch(smoke_spec, tmp_path) -> None:
    import pytest

    source = BrainMultimodalLM(
        TransformerLM(smoke_spec),
        vision_feature_dim=12,
        media_tokens=3,
        adapter_heads=4,
    )
    source.freeze_backbone()
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in source.state_dict().items()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    metadata = {
        "brainlab.adapter_format": "brainlab-multimodal-adapter-v2",
        "brainlab.base_model_sha256": "a" * 64,
        "brainlab.base_model_name": smoke_spec.name,
        "brainlab.media_tokens": "3",
        "brainlab.adapter_heads": "4",
        "brainlab.vision_feature_dim": "12",
        "brainlab.audio_feature_dim": "0",
        "brainlab.vision_encoder": "fixture/siglip",
        "brainlab.audio_encoder": "",
        "brainlab.backbone_frozen": "true",
    }
    path = tmp_path / "adapter.safetensors"
    save_file(state, str(path), metadata=metadata)
    with pytest.raises(ValueError, match="encoder mismatch"):
        load_multimodal_adapter(
            source,
            path,
            expected_base_sha256="a" * 64,
            expected_vision_encoder="different/encoder",
        )
