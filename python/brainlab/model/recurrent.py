from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from brainlab.model.layers import KVCache, RMSNorm, TransformerBlock, rope_table
from brainlab.spec.config import ModelSpec


class LoopedTransformerLM(nn.Module):
    """Parameter-shared Transformer with explicit recurrent depth.

    spec.n_layers is the effective depth. n_unique_cells controls how many
    independently parameterized Transformer cells are shared across iterations.
    The cache stores one K/V pair per execution, not per unique cell, because
    each recurrent execution sees a different hidden state.
    """

    def __init__(
        self,
        spec: ModelSpec,
        n_unique_cells: int = 4,
        gradient_checkpoint: bool = False,
        loop_gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        spec.validate()
        if type(n_unique_cells) is not int or not 1 <= n_unique_cells <= spec.n_layers:
            raise ValueError("n_unique_cells must be an integer in 1..spec.n_layers")
        if spec.n_layers % n_unique_cells:
            raise ValueError("spec.n_layers must be divisible by n_unique_cells")
        if type(gradient_checkpoint) is not bool:
            raise ValueError("gradient_checkpoint must be a boolean")
        if not isinstance(loop_gate_init, (int, float)) or not math.isfinite(loop_gate_init):
            raise ValueError("loop_gate_init must be finite")
        if not -8.0 <= loop_gate_init <= 8.0:
            raise ValueError("loop_gate_init must be between -8 and 8")

        self.spec = spec
        self.n_unique_cells = n_unique_cells
        self.iterations_per_cell = spec.n_layers // n_unique_cells
        self.effective_depth = spec.n_layers
        self.gradient_checkpoint = gradient_checkpoint

        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.drop = nn.Dropout(spec.dropout)
        self.cells = nn.ModuleList(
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
            )
            for _ in range(n_unique_cells)
        )
        self.loop_embeddings = nn.Parameter(
            torch.zeros(n_unique_cells, self.iterations_per_cell, spec.d_model)
        )
        self.loop_gates = nn.Parameter(
            torch.full((n_unique_cells, self.iterations_per_cell, spec.d_model), loop_gate_init)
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
        # The loop executes `effective_depth` residual blocks even though parameters are shared.
        residual_std = std / math.sqrt(2 * self.effective_depth)
        for cell in self.cells:
            nn.init.normal_(cell.attn.proj.weight, mean=0.0, std=residual_std)
            experts = getattr(cell.mlp, "experts", (cell.mlp,))
            for expert in experts:
                nn.init.normal_(expert.down.weight, mean=0.0, std=residual_std)

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        key = (str(device), dtype)
        cached = self._rope.get(key)
        if cached is None:
            cached = rope_table(
                self.spec.context_len, self.spec.head_dim, self.spec.rope_theta, device, dtype
            )
            self._rope[key] = cached
        return cached[0][:, :, :seq_len], cached[1][:, :, :seq_len]

    def _run_recurrent(
        self, hidden: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor]:
        auxiliary = hidden.new_zeros((), dtype=torch.float32)
        for cell_index, cell in enumerate(self.cells):
            for iteration in range(self.iterations_per_cell):
                conditioning = self.loop_embeddings[cell_index, iteration].to(hidden.dtype)
                conditioned = hidden + conditioning.view(1, 1, -1)
                if self.gradient_checkpoint and self.training:
                    from torch.utils.checkpoint import checkpoint

                    candidate, cell_aux = checkpoint(
                        cell, conditioned, cos, sin, use_reentrant=False
                    )
                else:
                    candidate, cell_aux = cell(conditioned, cos, sin)
                gate = torch.sigmoid(self.loop_gates[cell_index, iteration]).to(hidden.dtype)
                hidden = hidden + gate.view(1, 1, -1) * (candidate - conditioned)
                auxiliary = auxiliary + cell_aux.float()
        return self.final_norm(hidden), auxiliary / self.effective_depth

    def forward_embeddings(
        self,
        inputs_embeds: Tensor,
        targets: Tensor | None = None,
        loss_weights: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if (
            inputs_embeds.ndim != 3
            or inputs_embeds.shape[0] < 1
            or inputs_embeds.shape[-1] != self.spec.d_model
        ):
            raise ValueError(f"inputs_embeds must have shape B,T,{self.spec.d_model} with B >= 1")
        if not 0 < inputs_embeds.shape[1] <= self.spec.context_len:
            raise ValueError(f"embedding sequence length must be in 1..{self.spec.context_len}")
        if not inputs_embeds.is_floating_point():
            raise ValueError("inputs_embeds must use a floating-point dtype")

        hidden = self.drop(inputs_embeds)
        cos, sin = self.rope(hidden.shape[1], hidden.device, hidden.dtype)
        hidden, auxiliary = self._run_recurrent(hidden, cos, sin)
        logits = self.lm_head(hidden)
        if targets is None:
            return logits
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
        loss = (losses * weights).sum() / weights.sum().clamp_min(
            torch.finfo(weights.dtype).tiny
        )
        if self.training:
            loss = loss + auxiliary
        return logits, loss

    def forward(
        self,
        ids: Tensor,
        targets: Tensor | None = None,
        loss_weights: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if ids.ndim != 2 or ids.shape[0] < 1 or not 0 < ids.shape[1] <= self.spec.context_len:
            raise ValueError(
                f"expected nonempty B,T token ids with B >= 1 and T <= context_len {self.spec.context_len}"
            )
        return self.forward_embeddings(self.token_emb(ids), targets, loss_weights)

    @torch.no_grad()
    def forward_cached(
        self, ids: Tensor, cache: list[KVCache] | None = None
    ) -> tuple[Tensor, list[KVCache]]:
        if self.training:
            raise ValueError("KV caching requires model.eval()")
        if ids.ndim != 2 or ids.shape[0] < 1 or ids.shape[1] == 0:
            raise ValueError("expected nonempty B,T token ids with B >= 1")
        if cache is not None and len(cache) != self.effective_depth:
            raise ValueError("cache must contain one K/V pair per recurrent execution")

        offset = 0
        cache_dtype: torch.dtype | None = None
        if cache is not None:
            first = cache[0]
            if not isinstance(first, (tuple, list)) or len(first) != 2:
                raise ValueError("each cache entry must contain a key and value tensor")
            first_key = first[0]
            if not isinstance(first_key, Tensor) or first_key.ndim != 4:
                raise ValueError("cache tensors must have B,H,T,D shape")
            offset = first_key.shape[2]
            expected = (ids.shape[0], self.spec.n_kv_heads, offset, self.spec.head_dim)
            for pair in cache:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError("each cache entry must contain a key and value tensor")
                key, value = pair
                if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                    raise ValueError("cache key and value must be tensors")
                if key.ndim != 4 or value.ndim != 4:
                    raise ValueError("cache tensors must have B,H,T,D shape")
                if tuple(key.shape) != expected or tuple(value.shape) != expected:
                    raise ValueError("cache K/V shapes do not match model, batch or sequence length")
                if key.device != ids.device or value.device != ids.device:
                    raise ValueError("cache device mismatch")
                if key.dtype != value.dtype:
                    raise ValueError("cache key/value dtype mismatch")
                if cache_dtype is None:
                    cache_dtype = key.dtype
                elif key.dtype != cache_dtype:
                    raise ValueError("cache dtype must be consistent across recurrent executions")
        length = offset + ids.shape[1]
        if length > self.spec.context_len:
            raise ValueError(f"cached sequence exceeds context_len {self.spec.context_len}")

        hidden = self.token_emb(ids)
        cos, sin = self.rope(length, hidden.device, hidden.dtype)
        cos, sin = cos[:, :, offset:], sin[:, :, offset:]
        updated: list[KVCache] = []
        execution = 0
        for cell_index, cell in enumerate(self.cells):
            for iteration in range(self.iterations_per_cell):
                conditioning = self.loop_embeddings[cell_index, iteration].to(hidden.dtype)
                conditioned = hidden + conditioning.view(1, 1, -1)
                candidate, kv = cell.forward_cached(
                    conditioned, cos, sin, None if cache is None else cache[execution]
                )
                gate = torch.sigmoid(self.loop_gates[cell_index, iteration]).to(hidden.dtype)
                hidden = hidden + gate.view(1, 1, -1) * (candidate - conditioned)
                updated.append(kv)
                execution += 1
        return self.lm_head(self.final_norm(hidden)), updated
