from __future__ import annotations

import torch
from torch import Tensor, nn


class ModalityResampler(nn.Module):
    """Compress encoder features into a fixed number of Brain hidden-space tokens."""

    def __init__(
        self,
        feature_dim: int,
        d_model: int,
        num_tokens: int = 64,
        num_heads: int = 8,
        modality_id: int = 0,
    ) -> None:
        super().__init__()
        if min(feature_dim, d_model, num_tokens, num_heads) < 1:
            raise ValueError("feature_dim, d_model, num_tokens and num_heads must be positive")
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if modality_id < 0:
            raise ValueError("modality_id must be non-negative")
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.num_tokens = num_tokens
        self.input_projection = nn.Linear(feature_dim, d_model, bias=False)
        self.latents = nn.Parameter(torch.empty(1, num_tokens, d_model))
        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_attention = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm_output = nn.LayerNorm(d_model)
        nn.init.normal_(self.latents, mean=0.0, std=0.02)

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
            ModalityResampler(vision_feature_dim, d_model, media_tokens, adapter_heads, modality_id=1)
            if vision_feature_dim is not None else None
        )
        self.audio_adapter = (
            ModalityResampler(audio_feature_dim, d_model, media_tokens, adapter_heads, modality_id=2)
            if audio_feature_dim is not None else None
        )
        self._backbone_frozen = False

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
            prefix.append(self.vision_adapter(image_features, image_mask).to(text_embeddings.dtype))
        elif image_mask is not None:
            raise ValueError("image_mask supplied without image_features")
        if audio_features is not None:
            if self.audio_adapter is None:
                raise ValueError("audio features supplied but no audio adapter was configured")
            if audio_features.shape[0] != input_ids.shape[0]:
                raise ValueError("audio and text batch sizes differ")
            prefix.append(self.audio_adapter(audio_features, audio_mask).to(text_embeddings.dtype))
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
