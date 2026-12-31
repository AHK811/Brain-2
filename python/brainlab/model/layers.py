from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    x32 = x.float()
    inv = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (x32 * inv * weight.float()).to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        return rmsnorm(x, self.weight, self.eps)


def rope_table(seq_len: int, head_dim: int, theta: float, device: torch.device | str, dtype: torch.dtype = torch.float32) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    emb = torch.outer(pos, inv_freq)
    emb = torch.cat((emb, emb), dim=-1)
    return emb.cos().to(dtype=dtype).view(1, 1, seq_len, head_dim), emb.sin().to(dtype=dtype).view(1, 1, seq_len, head_dim)


def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos + rotate_half(x) * sin


KVCache = tuple[Tensor, Tensor]


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        dropout: float,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_kv_heads < 1 or n_heads < 1 or n_heads % n_kv_heads or head_dim < 2 or head_dim % 2:
            raise ValueError("invalid grouped-query attention dimensions")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_dim = n_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.dropout = dropout
        self.q_norm = RMSNorm(head_dim, norm_eps) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim, norm_eps) if qk_norm else nn.Identity()
        self.qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.q_dim, d_model, bias=False)

    @torch.no_grad()
    def head_diagnostics(self, x: Tensor, cos: Tensor, sin: Tensor) -> dict[str, Tensor]:
        """Return per-head entropy and output contributions for offline analysis.

        This diagnostic explicitly forms attention probabilities and is quadratic in
        sequence length. Do not call it on the normal training or generation path.
        """
        if x.ndim != 3 or x.shape[-1] != self.qkv.in_features:
            raise ValueError("x must have shape B,T,d_model")
        batch, sequence, width = x.shape
        if sequence < 1:
            raise ValueError("diagnostics need at least one token")
        q, k, v = self.qkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        repeat = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(repeat, dim=1).float()
        v = v.repeat_interleave(repeat, dim=1).float()
        scores = torch.matmul(q.float(), k.transpose(-2, -1)) * self.scale
        causal = torch.ones(sequence, sequence, dtype=torch.bool, device=x.device).triu(1)
        probabilities = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
        entropy = -(
            probabilities * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
        ).sum(dim=-1).mean(dim=(0, 2))
        values = torch.matmul(probabilities, v)
        value_rms = values.square().mean(dim=(0, 2, 3)).sqrt()
        contributions = []
        for head in range(self.n_heads):
            start = head * self.head_dim
            stop = start + self.head_dim
            projected = F.linear(values[:, head], self.proj.weight[:, start:stop].float())
            contributions.append(projected.square().mean().sqrt())
        contribution_rms = torch.stack(contributions)
        contribution_share = contribution_rms / contribution_rms.sum().clamp_min(
            torch.finfo(contribution_rms.dtype).tiny
        )
        return {
            "attention_entropy": entropy,
            "head_value_rms": value_rms,
            "projection_contribution_rms": contribution_rms,
            "projection_contribution_share": contribution_share,
        }

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None = None) -> tuple[Tensor, KVCache]:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        offset = 0
        if cache is not None:
            offset = cache[0].shape[2]
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        mask = None
        if offset and t > 1:
            query_positions = offset + torch.arange(t, device=x.device)
            mask = torch.arange(k.shape[2], device=x.device)[None, :] <= query_positions[:, None]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=offset == 0,
            scale=self.scale,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=self.n_heads != self.n_kv_heads,
        )
        return self.proj(out.transpose(1, 2).reshape(b, t, self.q_dim)), (k, v)


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SparseMoE(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden: int,
        n_experts: int,
        experts_per_token: int,
        shared_expert: bool = False,
    ) -> None:
        super().__init__()
        self.experts_per_token = experts_per_token
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLUMLP(d_model, hidden) for _ in range(n_experts))
        self.shared_expert = SwiGLUMLP(d_model, hidden) if shared_expert else None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        flat = x.reshape(-1, x.shape[-1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(flat.float(), self.router.weight.float())
            selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :self.experts_per_token]
            weights = scores.gather(1, selected).softmax(dim=-1)
            probabilities = scores.softmax(dim=-1)
        out = torch.zeros_like(flat)
        if self.shared_expert is not None:
            out = out + self.shared_expert(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = torch.where(selected == index)
            if tokens.numel():
                values = expert(flat[tokens])
                contribution = values * weights[tokens, slots, None].to(values.dtype)
                out.index_add_(0, tokens, contribution.to(out.dtype))
        if self.training:
            frequency = F.one_hot(selected, len(self.experts)).float().mean(dim=(0, 1))
            balance = len(self.experts) * (probabilities.mean(dim=0) * frequency).sum()
            # Switch-style router z-loss discourages excessively large router logits.
            z_loss = torch.logsumexp(scores, dim=-1).square().mean()
        else:
            balance = x.new_zeros((), dtype=torch.float32)
            z_loss = x.new_zeros((), dtype=torch.float32)
        return out.view_as(x), balance, z_loss


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int,
                 hidden: int, dropout: float, rms_eps: float, n_experts: int, experts_per_token: int,
                 router_aux_loss_coef: float = 0.0, router_z_loss_coef: float = 0.0,
                 shared_expert: bool = False, qk_norm: bool = False) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, rms_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads, head_dim, dropout, qk_norm, rms_eps)
        self.mlp_norm = RMSNorm(d_model, rms_eps)
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef
        self.mlp = (
            SwiGLUMLP(d_model, hidden)
            if n_experts == 1 and not shared_expert
            else SparseMoE(d_model, hidden, n_experts, experts_per_token, shared_expert)
        )

    def _forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None) -> tuple[Tensor, Tensor, KVCache]:
        attention, updated = self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + attention
        normalized = self.mlp_norm(x)
        if isinstance(self.mlp, SparseMoE):
            residual, balance, z_loss = self.mlp(normalized)
            auxiliary = self.router_aux_loss_coef * balance + self.router_z_loss_coef * z_loss
        else:
            residual = self.mlp(normalized)
            auxiliary = x.new_zeros((), dtype=torch.float32)
        return x + residual, auxiliary, updated

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        x, balance, _ = self._forward(x, cos, sin, None)
        return x, balance

    def forward_cached(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None) -> tuple[Tensor, KVCache]:
        x, _, updated = self._forward(x, cos, sin, cache)
        return x, updated
