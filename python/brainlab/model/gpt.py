from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from brainlab.model.layers import KVCache, RMSNorm, SparseMoE, TransformerBlock, rope_table
from brainlab.spec.config import ModelSpec


class TransformerLM(nn.Module):
    def __init__(self, spec: ModelSpec, gradient_checkpoint: bool = False) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.gradient_checkpoint = gradient_checkpoint
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                spec.d_model,
                spec.n_heads,
                spec.n_kv_heads,
                spec.head_dim,
                spec.mlp_hidden,
                spec.dropout,
                spec.rms_norm_eps,
                spec.n_experts,
                spec.experts_per_token,
                spec.router_aux_loss_coef,
                spec.router_z_loss_coef,
                spec.shared_expert,
                spec.qk_norm,
            )
            for _ in range(spec.n_layers)
        )
        self.final_norm = RMSNorm(spec.d_model, spec.rms_norm_eps)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        if spec.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        self._rope: dict[tuple[str, torch.dtype], tuple[Tensor, Tensor]] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.spec.init_std
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        residual_std = std / math.sqrt(2 * self.residual_scale_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            experts = block.mlp.experts if isinstance(block.mlp, SparseMoE) else (block.mlp,)
            if isinstance(block.mlp, SparseMoE) and block.mlp.shared_expert is not None:
                experts = (*experts, block.mlp.shared_expert)
            for expert in experts:
                nn.init.normal_(expert.down.weight, mean=0.0, std=residual_std)

    @property
    def residual_scale_layers(self) -> int:
        return self.spec.residual_scale_layers

    def rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        key = (str(device), dtype)
        cached = self._rope.get(key)
        if cached is None:
            cached = rope_table(self.spec.context_len, self.spec.head_dim, self.spec.rope_theta, device, dtype)
            self._rope[key] = cached
        return cached[0][:, :, :seq_len], cached[1][:, :, :seq_len]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _hidden_from_embeddings(self, inputs_embeds: Tensor) -> tuple[Tensor, Tensor]:
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[-1] != self.spec.d_model:
            raise ValueError(f"inputs_embeds must have shape B,T,{self.spec.d_model}")
        if not 0 < inputs_embeds.shape[1] <= self.spec.context_len:
            raise ValueError(f"embedding sequence length must be in 1..{self.spec.context_len}")
        if not inputs_embeds.is_floating_point():
            raise ValueError("inputs_embeds must use a floating-point dtype")
        x = self.drop(inputs_embeds)
        cos, sin = self.rope(x.shape[1], x.device, x.dtype)
        balance = x.new_zeros((), dtype=torch.float32)
        for block in self.blocks:
            if self.gradient_checkpoint and self.training:
                x, auxiliary = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x, auxiliary = block(x, cos, sin)
            balance = balance + auxiliary
        return self.final_norm(x), balance / self.spec.n_layers

    def _hidden(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        if ids.ndim != 2 or not 0 < ids.shape[-1] <= self.spec.context_len:
            raise ValueError(f"expected nonempty B,T token ids with T <= context_len {self.spec.context_len}")
        return self._hidden_from_embeddings(self.token_emb(ids))

    def hidden(self, ids: Tensor) -> Tensor:
        return self._hidden(ids)[0]

    def forward_embeddings(
        self,
        inputs_embeds: Tensor,
        targets: Tensor | None = None,
        loss_weights: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Run the shared Transformer over caller-projected modality/text embeddings."""
        if targets is None:
            h, _ = self._hidden_from_embeddings(inputs_embeds)
            return self.lm_head(h)
        logits, loss_sum, weight_sum, auxiliary = self.forward_embeddings_loss_components(
            inputs_embeds, targets, loss_weights
        )
        loss = loss_sum / weight_sum.clamp_min(torch.finfo(weight_sum.dtype).tiny) + auxiliary
        return logits, loss

    def forward_embeddings_loss_components(
        self,
        inputs_embeds: Tensor,
        targets: Tensor,
        loss_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h, auxiliary = self._hidden_from_embeddings(inputs_embeds)
        logits = self.lm_head(h)
        if targets.shape != inputs_embeds.shape[:2]:
            raise ValueError("targets must have the same B,T shape as inputs_embeds")
        losses = F.cross_entropy(
            logits.float().reshape(-1, self.spec.vocab_size),
            targets.reshape(-1),
            ignore_index=-1,
            reduction="none",
        ).view_as(targets)
        weights = targets.ne(-1).to(losses.dtype)
        if loss_weights is not None:
            if loss_weights.shape != targets.shape:
                raise ValueError("loss_weights must have the same B,T shape as targets")
            if not torch.isfinite(loss_weights).all() or (loss_weights < 0).any():
                raise ValueError("loss_weights must be finite and non-negative")
            weights = weights * loss_weights
        return logits, (losses * weights).sum(), weights.sum(), auxiliary

    def forward_loss_components(
        self,
        ids: Tensor,
        targets: Tensor,
        loss_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.forward_embeddings_loss_components(self.token_emb(ids), targets, loss_weights)

    def forward(
        self,
        ids: Tensor,
        targets: Tensor | None = None,
        loss_weights: Tensor | None = None,
        return_loss_components: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        if return_loss_components:
            if targets is None:
                raise ValueError("loss components require targets")
            return self.forward_loss_components(ids, targets, loss_weights)
        embeddings = self.token_emb(ids)
        return self.forward_embeddings(embeddings, targets, loss_weights)

    @torch.no_grad()
    def forward_cached(self, ids: Tensor, cache: list[KVCache] | None = None) -> tuple[Tensor, list[KVCache]]:
        if self.training:
            raise ValueError("KV caching requires model.eval()")
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("expected nonempty B,T token ids")
        offset = 0
        if cache is not None:
            if len(cache) != len(self.blocks):
                raise ValueError("cache must contain one K/V pair per layer")
            if any(not isinstance(layer_cache, KVCache) for layer_cache in cache):
                raise ValueError("cache must contain one KVCache per layer")
            offset = cache[0].length
            expected_prefix = (ids.shape[0], self.spec.n_kv_heads)
            for layer_cache in cache:
                k, v = layer_cache.keys, layer_cache.values
                if (
                    layer_cache.length != offset
                    or tuple(k.shape[:2]) != expected_prefix
                    or tuple(v.shape[:2]) != expected_prefix
                    or k.shape[3] != self.spec.head_dim
                    or v.shape[3] != self.spec.head_dim
                    or k.shape[2] < offset
                    or v.shape[2] < offset
                ):
                    raise ValueError("cache K/V shapes do not match model, batch or sequence length")
                if k.device != ids.device or v.device != ids.device or k.dtype != v.dtype:
                    raise ValueError("cache device or dtype mismatch")
        length = offset + ids.shape[1]
        if length > self.spec.context_len:
            raise ValueError(f"cached sequence exceeds context_len {self.spec.context_len}")
        x = self.token_emb(ids)
        cos, sin = self.rope(length, x.device, x.dtype)
        cos, sin = cos[:, :, offset:], sin[:, :, offset:]
        updated = []
        for index, block in enumerate(self.blocks):
            x, kv = block.forward_cached(x, cos, sin, None if cache is None else cache[index])
            updated.append(kv)
        return self.lm_head(self.final_norm(x)), updated

    @torch.no_grad()
    def last_token_hidden(self, ids: Tensor) -> Tensor:
        return self.hidden(ids)[:, -1, :]
