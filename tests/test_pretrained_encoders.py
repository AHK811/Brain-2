from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from brainlab.model.pretrained_encoders import FrozenSigLIP2Encoder, FrozenWhisperEncoder
from brainlab.model.tts import KokoroSpeechOutput


class FakeProcessor:
    def __call__(self, **kwargs):
        if "images" in kwargs:
            batch = len(kwargs["images"])
            return {
                "pixel_values": torch.ones(batch, 3, 8, 8),
                "pixel_attention_mask": torch.ones(batch, 8, 8, dtype=torch.bool),
                "spatial_shapes": torch.full((batch, 2), 8, dtype=torch.long),
            }
        assert kwargs["sampling_rate"] == 16000
        return {"input_features": torch.ones(len(kwargs["audio"]), 80, 3000)}


class FakeVisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(hidden_size=4)

    def forward(self, pixel_values, pixel_attention_mask, spatial_shapes):
        assert pixel_attention_mask.shape == (pixel_values.shape[0], 8, 8)
        assert spatial_shapes.shape == (pixel_values.shape[0], 2)
        assert spatial_shapes.dtype == torch.long
        return SimpleNamespace(last_hidden_state=torch.ones(pixel_values.shape[0], 7, 4))


class FakeSigLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = FakeVisionTower()


class FakeWhisperEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, input_features):
        return SimpleNamespace(last_hidden_state=torch.ones(input_features.shape[0], 12, 8))


class FakeWhisper(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeWhisperEncoder()
        self.config = SimpleNamespace(d_model=8)


def test_frozen_siglip_encoder_returns_visual_tokens() -> None:
    encoder = FrozenSigLIP2Encoder(model=FakeSigLIP(), processor=FakeProcessor(), device="cpu")
    result = encoder([object(), object()])
    assert result.shape == (2, 7, 4)
    assert not encoder.training and not encoder.model.training
    encoder.train()
    assert not encoder.training and not encoder.model.training
    assert all(not parameter.requires_grad for parameter in encoder.parameters())


def test_frozen_whisper_encoder_requires_16khz_and_returns_temporal_tokens() -> None:
    encoder = FrozenWhisperEncoder(model=FakeWhisper(), processor=FakeProcessor(), device="cpu")
    result = encoder(torch.zeros(2, 16000), sampling_rate=16000)
    assert result.shape == (2, 12, 8)
    with pytest.raises(ValueError, match="16,000 Hz"):
        encoder(torch.zeros(2, 16000), sampling_rate=48000)
    with pytest.raises(ValueError, match="mono and finite"):
        encoder([np.asarray([0.0, np.nan], dtype=np.float32)])
    with pytest.raises(ValueError, match="30-second encoder window"):
        encoder(torch.zeros(1, 30 * 16000 + 1), sampling_rate=16000)


def test_kokoro_backend_concatenates_output_chunks() -> None:
    def fake_pipeline(text, *, voice, speed, split_pattern):
        assert text == "hello world" and voice == "af_bella" and speed == 1.0
        yield "hello", "HH AH0", np.asarray([0.1, 0.2], dtype=np.float32)
        yield "world", "W ER1 L D", np.asarray([0.3], dtype=np.float32)

    backend = KokoroSpeechOutput(pipeline=fake_pipeline)
    result = backend.synthesize("hello world")
    assert result.sample_rate == 24000 and result.language == "en"
    assert np.allclose(result.waveform, [0.1, 0.2, 0.3])


def test_kokoro_backend_rejects_empty_text_and_unvalidated_language() -> None:
    with pytest.raises(ValueError, match="American or British English"):
        KokoroSpeechOutput(lang_code="h", pipeline=lambda *args, **kwargs: [])
    backend = KokoroSpeechOutput(pipeline=lambda *args, **kwargs: [])
    with pytest.raises(ValueError, match="non-empty"):
        backend.synthesize("  ")


def test_frozen_siglip_requires_spatial_shapes_from_processor() -> None:
    class MissingSpatialProcessor:
        def __call__(self, **kwargs):
            return {"pixel_values": torch.ones(len(kwargs["images"]), 3, 8, 8)}

    encoder = FrozenSigLIP2Encoder(
        model=FakeSigLIP(),
        processor=MissingSpatialProcessor(),
        device="cpu",
    )
    with pytest.raises(ValueError, match="spatial_shapes"):
        encoder([object()])
