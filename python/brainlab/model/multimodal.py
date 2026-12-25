from __future__ import annotations

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn


class ModalityResampler(nn.Module):
    """Compress encoder features into a fixed number of Brain hidden-space tokens."""

    def __init__(
        self,
        feature_dim: int,
        d_model: int,
        num_tokens: int = 64,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if min(feature_dim, d_model, num_tokens, num_heads) < 1:
            raise ValueError("feature_dim, d_model, num_tokens and num_heads must be positive")
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.num_tokens = num_tokens
        self.input_projection = nn.Linear(feature_dim, d_model, bias=False)
        self.latents = nn.Parameter(torch.empty(1, num_tokens, d_model))
        self.modality_embedding = nn.Parameter(torch.empty(1, 1, d_model))
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_attention = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm_output = nn.LayerNorm(d_model)
        nn.init.normal_(self.latents, mean=0.0, std=0.02)
        nn.init.normal_(self.modality_embedding, mean=0.0, std=0.02)

    def forward(self, features: Tensor, feature_mask: Tensor | None = None) -> Tensor:
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError(f"features must have shape B,N,{self.feature_dim}")
        if features.shape[1] < 1:
            raise ValueError("features must contain at least one encoder token")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        key_padding_mask = None
        if feature_mask is not None:
            if feature_mask.shape != features.shape[:2] or feature_mask.dtype != torch.bool:
                raise ValueError("feature_mask must be a boolean B,N valid-token mask")
            if not feature_mask.any(dim=1).all():
                raise ValueError("every sample must contain at least one valid feature token")
            key_padding_mask = ~feature_mask
        memory = self.input_projection(features)
        queries = self.latents.expand(features.shape[0], -1, -1).to(dtype=memory.dtype)
        attended, _ = self.cross_attention(
            queries, memory, memory, key_padding_mask=key_padding_mask, need_weights=False
        )
        hidden = self.norm_attention(queries + attended)
        hidden = self.norm_output(hidden + self.feed_forward(hidden))
        return hidden + self.modality_embedding.to(dtype=hidden.dtype)


class MediaConditionedView(nn.Module):
    """Inference view that binds media features to ordinary token-based generation.

    This compatibility path recomputes the full multimodal context on every decode
    step because the current multimodal wrapper does not expose a merged KV cache.
    It is correct but slower than the text-only cached path.
    """

    def __init__(
        self,
        model: "BrainMultimodalLM",
        *,
        image_features: Tensor | None = None,
        audio_features: Tensor | None = None,
        image_mask: Tensor | None = None,
        audio_mask: Tensor | None = None,
    ) -> None:
        super().__init__()
        if image_features is None and audio_features is None:
            raise ValueError("at least one image or audio feature tensor is required")
        self.model = model
        self.register_buffer(
            "image_features",
            None if image_features is None else image_features.detach(),
            persistent=False,
        )
        self.register_buffer(
            "audio_features",
            None if audio_features is None else audio_features.detach(),
            persistent=False,
        )
        self.register_buffer(
            "image_mask",
            None if image_mask is None else image_mask.detach(),
            persistent=False,
        )
        self.register_buffer(
            "audio_mask",
            None if audio_mask is None else audio_mask.detach(),
            persistent=False,
        )

    @property
    def spec(self):
        return self.model.backbone.spec

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.model(
            input_ids,
            image_features=self.image_features,
            audio_features=self.audio_features,
            image_mask=self.image_mask,
            audio_mask=self.audio_mask,
        )


class BrainMultimodalLM(nn.Module):
    """Shared Brain language backbone with frozen-encoder feature adapters.

    The vision/audio encoder remains external; this wrapper trains resamplers and
    projectors and passes their tokens through the ordinary Brain Transformer.
    """

    def __init__(
        self,
        backbone: nn.Module,
        vision_feature_dim: int | None = None,
        audio_feature_dim: int | None = None,
        media_tokens: int = 64,
        adapter_heads: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        d_model = backbone.spec.d_model
        self.vision_adapter = (
            ModalityResampler(vision_feature_dim, d_model, media_tokens, adapter_heads)
            if vision_feature_dim is not None else None
        )
        self.audio_adapter = (
            ModalityResampler(audio_feature_dim, d_model, media_tokens, adapter_heads)
            if audio_feature_dim is not None else None
        )
        self._backbone_frozen = False

    @property
    def spec(self):
        return self.backbone.spec

    def condition_on_media(
        self,
        *,
        image_features: Tensor | None = None,
        audio_features: Tensor | None = None,
        image_mask: Tensor | None = None,
        audio_mask: Tensor | None = None,
    ) -> MediaConditionedView:
        """Create an inference wrapper accepted by the standard token generation API."""
        return MediaConditionedView(
            self,
            image_features=image_features,
            audio_features=audio_features,
            image_mask=image_mask,
            audio_mask=audio_mask,
        )

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self._backbone_frozen = True

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(True)
        self._backbone_frozen = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        loss_weights: Tensor | None = None,
        image_features: Tensor | None = None,
        audio_features: Tensor | None = None,
        image_mask: Tensor | None = None,
        audio_mask: Tensor | None = None,
    ):
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be a nonempty B,T tensor")
        text_embeddings = self.backbone.token_emb(input_ids)
        prefix: list[Tensor] = []
        if image_features is not None:
            if self.vision_adapter is None:
                raise ValueError("image features supplied but no vision adapter was configured")
            if image_features.shape[0] != input_ids.shape[0]:
                raise ValueError("image and text batch sizes differ")
            vision_features = image_features.to(
                device=text_embeddings.device,
                dtype=self.vision_adapter.input_projection.weight.dtype,
            )
            vision_mask = None if image_mask is None else image_mask.to(device=text_embeddings.device)
            prefix.append(self.vision_adapter(vision_features, vision_mask).to(text_embeddings.dtype))
        elif image_mask is not None:
            raise ValueError("image_mask supplied without image_features")
        if audio_features is not None:
            if self.audio_adapter is None:
                raise ValueError("audio features supplied but no audio adapter was configured")
            if audio_features.shape[0] != input_ids.shape[0]:
                raise ValueError("audio and text batch sizes differ")
            acoustic_features = audio_features.to(
                device=text_embeddings.device,
                dtype=self.audio_adapter.input_projection.weight.dtype,
            )
            acoustic_mask = None if audio_mask is None else audio_mask.to(device=text_embeddings.device)
            prefix.append(self.audio_adapter(acoustic_features, acoustic_mask).to(text_embeddings.dtype))
        elif audio_mask is not None:
            raise ValueError("audio_mask supplied without audio_features")
        embeddings = torch.cat([*prefix, text_embeddings], dim=1) if prefix else text_embeddings
        if embeddings.shape[1] > self.backbone.spec.context_len:
            raise ValueError(
                f"multimodal sequence has {embeddings.shape[1]} tokens, "
                f"exceeding context_len {self.backbone.spec.context_len}"
            )
        if targets is not None and prefix:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same B,T shape as input_ids")
            prefix_targets = torch.full(
                (input_ids.shape[0], embeddings.shape[1] - input_ids.shape[1]),
                -1,
                dtype=targets.dtype,
                device=targets.device,
            )
            targets = torch.cat((prefix_targets, targets), dim=1)
            if loss_weights is not None:
                prefix_weights = torch.zeros_like(prefix_targets, dtype=loss_weights.dtype)
                loss_weights = torch.cat((prefix_weights, loss_weights), dim=1)
        return self.backbone.forward_embeddings(embeddings, targets, loss_weights)



def load_multimodal_adapter(
    model: BrainMultimodalLM,
    path,
    *,
    expected_base_sha256: str,
    expected_vision_encoder: str | None = None,
    expected_audio_encoder: str | None = None,
) -> dict[str, str]:
    """Load adapter weights only when their full encoder and adapter contract matches."""
    from pathlib import Path

    destination = Path(path)
    if not destination.is_file():
        raise FileNotFoundError(destination)
    if len(expected_base_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_base_sha256
    ):
        raise ValueError("expected_base_sha256 must be a lowercase SHA-256 hex digest")
    with safe_open(str(destination), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
    if metadata.get("brainlab.adapter_format") != "brainlab-multimodal-adapter-v2":
        raise ValueError("unsupported Brain multimodal adapter format")
    if metadata.get("brainlab.base_model_sha256") != expected_base_sha256:
        raise ValueError("adapter was trained for a different base-model checkpoint")
    if metadata.get("brainlab.base_model_name") != model.backbone.spec.name:
        raise ValueError("adapter base-model name differs from the loaded backbone")
    if metadata.get("brainlab.backbone_frozen") != "true":
        raise ValueError("adapter bundle was not saved with a frozen language backbone")
    configured = {
        "vision": model.vision_adapter,
        "audio": model.audio_adapter,
    }
    expected_encoders = {
        "vision": expected_vision_encoder,
        "audio": expected_audio_encoder,
    }
    for modality, adapter in configured.items():
        declared = int(metadata.get(f"brainlab.{modality}_feature_dim", "0"))
        actual = adapter.feature_dim if adapter is not None else 0
        if declared != actual:
            raise ValueError(
                f"{modality} feature dimension mismatch: adapter has {actual}, bundle declares {declared}"
            )
        declared_encoder = metadata.get(f"brainlab.{modality}_encoder", "")
        expected_encoder = expected_encoders[modality]
        if adapter is not None:
            if not expected_encoder:
                raise ValueError(f"expected_{modality}_encoder is required to load this adapter")
            if declared_encoder != expected_encoder:
                raise ValueError(
                    f"{modality} encoder mismatch: configured {expected_encoder!r}, "
                    f"bundle requires {declared_encoder!r}"
                )
        elif expected_encoder is not None or declared_encoder:
            raise ValueError(f"{modality} encoder supplied for an unconfigured adapter")
    configured_heads = {
        adapter.cross_attention.num_heads
        for adapter in configured.values()
        if adapter is not None
    }
    if len(configured_heads) != 1:
        raise ValueError("configured modality adapters must use the same attention-head count")
    actual_heads = next(iter(configured_heads))
    declared_heads = int(metadata.get("brainlab.adapter_heads", "0"))
    if declared_heads != actual_heads:
        raise ValueError(
            f"adapter head-count mismatch: model has {actual_heads}, bundle declares {declared_heads}"
        )
    media_tokens = int(metadata.get("brainlab.media_tokens", "0"))
    configured_tokens = next(
        (adapter.num_tokens for adapter in configured.values() if adapter is not None),
        0,
    )
    if media_tokens != configured_tokens:
        raise ValueError(
            f"media token count mismatch: model has {configured_tokens}, bundle declares {media_tokens}"
        )
    tensors = load_file(str(destination), device="cpu")
    expected = {
        name
        for name in model.state_dict()
        if name.startswith(("vision_adapter.", "audio_adapter."))
    }
    if not expected or set(tensors) != expected:
        missing = sorted(expected - set(tensors))
        unexpected = sorted(set(tensors) - expected)
        raise ValueError(f"adapter tensor mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    state = model.state_dict()
    for name, tensor in tensors.items():
        if tuple(tensor.shape) != tuple(state[name].shape):
            raise ValueError(
                f"adapter tensor {name} shape {tuple(tensor.shape)} != expected {tuple(state[name].shape)}"
            )
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"adapter tensor {name} must be finite floating-point data")
    result = model.load_state_dict(tensors, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected adapter keys: {result.unexpected_keys}")
    return metadata
