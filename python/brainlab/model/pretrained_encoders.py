from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn


def _transformers():
    try:
        from transformers import AutoModel, AutoProcessor, WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "pretrained Brain encoders require optional dependencies; "
            "install pip install -e .[encoders]"
        ) from exc
    return AutoModel, AutoProcessor, WhisperModel


class _FrozenEncoder(nn.Module):
    def __init__(self, model: nn.Module, device: str | torch.device) -> None:
        super().__init__()
        self.model = model.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = torch.device(device)
        self.eval()

    def train(self, mode: bool = True):
        # Frozen encoders must remain in inference mode even when a parent calls train().
        # This prevents dropout and running-stat updates in the pretrained backbone.
        super().train(False)
        self.model.eval()
        return self


class FrozenSigLIP2Encoder(_FrozenEncoder):
    """Frozen SigLIP 2 vision tower returning patch/visual-token features."""

    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-224",
        *,
        device: str | torch.device = "cpu",
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        if model is None or processor is None:
            auto_model, auto_processor, _ = _transformers()
            if model is None:
                model = auto_model.from_pretrained(model_id)
            if processor is None:
                processor = auto_processor.from_pretrained(model_id)
        super().__init__(model, device)
        if not hasattr(self.model, "vision_model"):
            raise ValueError("SigLIP2 checkpoint must expose vision_model")
        self.processor = processor
        self.output_dim = int(self.model.vision_model.config.hidden_size)

    @torch.inference_mode()
    def forward(self, images: Any) -> Tensor:
        items = list(images) if isinstance(images, (list, tuple)) else [images]
        if not items:
            raise ValueError("at least one image is required")
        encoded = self.processor(images=items, return_tensors="pt")
        inputs = {}
        for key in ("pixel_values", "pixel_attention_mask", "spatial_shapes"):
            if key in encoded:
                inputs[key] = encoded[key].to(self.device)
        missing = {"pixel_values", "spatial_shapes"} - set(inputs)
        if missing:
            raise ValueError(
                f"SigLIP2 processor is missing required inputs: {sorted(missing)}"
            )
        if inputs["spatial_shapes"].shape != (len(items), 2):
            raise ValueError("SigLIP2 spatial_shapes must have shape B,2")
        output = self.model.vision_model(**inputs).last_hidden_state
        if output.ndim != 3 or output.shape[0] != len(items) or output.shape[-1] != self.output_dim:
            raise RuntimeError(f"SigLIP2 returned invalid visual feature shape {tuple(output.shape)}")
        return output.float()


class FrozenWhisperEncoder(_FrozenEncoder):
    """Frozen multilingual Whisper encoder returning temporal speech features.

    Audio must be mono 16 kHz floating-point waveforms. Resampling and channel
    mixing must be performed explicitly by the caller, not silently here.
    """

    def __init__(
        self,
        model_id: str = "openai/whisper-tiny",
        *,
        device: str | torch.device = "cpu",
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        if model is None or processor is None:
            _, auto_processor, whisper_model = _transformers()
            if model is None:
                model = whisper_model.from_pretrained(model_id)
            if processor is None:
                processor = auto_processor.from_pretrained(model_id)
        super().__init__(model, device)
        if not hasattr(self.model, "encoder"):
            raise ValueError("Whisper checkpoint must expose an encoder")
        self.processor = processor
        self.output_dim = int(self.model.config.d_model)

    @torch.inference_mode()
    def forward(
        self,
        waveforms: Tensor | Sequence[Sequence[float]] | Sequence[np.ndarray],
        *,
        sampling_rate: int = 16000,
    ) -> Tensor:
        if sampling_rate != 16000:
            raise ValueError("Whisper encoder input must be resampled to 16,000 Hz")
        if isinstance(waveforms, Tensor):
            if waveforms.ndim == 1:
                audio = [waveforms.detach().cpu().float().numpy()]
            elif waveforms.ndim == 2:
                audio = [row.detach().cpu().float().numpy() for row in waveforms]
            else:
                raise ValueError("waveforms tensor must be mono [samples] or [batch,samples]")
        else:
            audio = [np.asarray(row, dtype=np.float32) for row in waveforms]
        if not audio:
            raise ValueError("at least one audio waveform is required")
        max_samples = sampling_rate * 30
        for index, waveform in enumerate(audio):
            if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
                raise ValueError(f"waveform {index} must be nonempty, mono and finite")
            if waveform.size > max_samples:
                raise ValueError(
                    f"waveform {index} is longer than Whisper's 30-second encoder window; "
                    "split it into clips of at most 30 seconds before encoding"
                )
        encoded = self.processor(audio=audio, sampling_rate=sampling_rate, return_tensors="pt")
        if "input_features" not in encoded:
            raise ValueError("Whisper processor did not return input_features")
        features = encoded["input_features"].to(self.device)
        output = self.model.encoder(input_features=features).last_hidden_state
        if output.ndim != 3 or output.shape[0] != len(audio) or output.shape[-1] != self.output_dim:
            raise RuntimeError(f"Whisper returned invalid audio feature shape {tuple(output.shape)}")
        return output.float()
