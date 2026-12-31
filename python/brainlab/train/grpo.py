from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class GRPOResult:
    loss: Tensor
    policy_loss: Tensor
    reference_kl: Tensor
    clip_fraction: Tensor


def group_relative_advantages(rewards: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Normalize each prompt's completion rewards independently (population std)."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape [prompt_count, group_size>=2]")
    if not rewards.is_floating_point() or not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite floating-point values")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    center = rewards.mean(dim=1, keepdim=True)
    scale = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - center) / (scale + epsilon)


def response_log_probs(logits: Tensor, token_ids: Tensor, response_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return causal next-token log-probs and the shifted response mask."""
    if logits.ndim != 3 or token_ids.ndim != 2 or response_mask.shape != token_ids.shape:
        raise ValueError("expected logits [B,T,V] and token_ids/response_mask [B,T]")
    if logits.shape[:2] != token_ids.shape or token_ids.shape[1] < 2:
        raise ValueError("logits and token_ids shapes must match and contain at least two tokens")
    if response_mask.dtype is not torch.bool:
        raise ValueError("response_mask must be boolean")
    labels = token_ids[:, 1:]
    if labels.min() < 0 or labels.max() >= logits.shape[-1]:
        raise ValueError("token id is outside the logits vocabulary")
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1), response_mask[:, 1:]


def grpo_loss(
    policy_log_probs: Tensor,
    old_policy_log_probs: Tensor,
    reference_log_probs: Tensor,
    advantages: Tensor,
    response_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    kl_coefficient: float = 0.02,
) -> GRPOResult:
    """Clipped group-relative policy loss with the nonnegative k3 reference-KL estimate."""
    if policy_log_probs.ndim != 2:
        raise ValueError("token log-probabilities must have shape [completion_count, response_length]")
    if not policy_log_probs.is_floating_point():
        raise ValueError("token log-probabilities must be floating-point tensors")
    shape = policy_log_probs.shape
    if old_policy_log_probs.shape != shape or reference_log_probs.shape != shape:
        raise ValueError("policy, old-policy, and reference log-probability shapes must match")
    if response_mask.shape != shape or response_mask.dtype is not torch.bool:
        raise ValueError("response_mask must be boolean and match the log-probability shapes")
    if advantages.shape != (shape[0],):
        raise ValueError("advantages must contain one scalar per completion")
    if shape[0] < 2 or not response_mask.any(dim=1).all():
        raise ValueError("GRPO requires at least two completions and one response token per completion")
    if not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be between zero and one")
    if not math.isfinite(kl_coefficient) or kl_coefficient < 0:
        raise ValueError("kl_coefficient must be finite and nonnegative")
    values = (policy_log_probs, old_policy_log_probs, reference_log_probs, advantages)
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError("GRPO inputs must be finite")

    mask = response_mask.to(policy_log_probs.dtype)
    log_ratio = (policy_log_probs - old_policy_log_probs).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    expanded_advantages = advantages.to(policy_log_probs.dtype).unsqueeze(1)
    unclipped = ratio * expanded_advantages
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * expanded_advantages
    denominator = mask.sum().clamp_min(1.0)
    policy_loss = -(torch.minimum(unclipped, clipped) * mask).sum() / denominator

    reference_delta = (reference_log_probs - policy_log_probs).clamp(-20.0, 20.0)
    token_kl = reference_delta.exp() - reference_delta - 1.0
    reference_kl = (token_kl * mask).sum() / denominator
    clip_fraction = (((ratio - 1.0).abs() > clip_epsilon).to(mask.dtype) * mask).sum() / denominator
    loss = policy_loss + kl_coefficient * reference_kl
    return GRPOResult(loss, policy_loss, reference_kl, clip_fraction)


def grpo_update(
    policy_model: torch.nn.Module,
    reference_model: torch.nn.Module,
    optimizer: Any,
    input_ids: Tensor,
    old_policy_log_probs: Tensor,
    advantages: Tensor,
    response_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    kl_coefficient: float = 0.02,
    max_grad_norm: float | None = 1.0,
) -> GRPOResult:
    """Apply one optimizer update; rollout sampling and reward scoring stay caller-owned."""
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be finite and positive when configured")
    policy_logits = policy_model(input_ids)
    if not isinstance(policy_logits, Tensor):
        raise ValueError("policy model must return logits when called without targets")
    current_log_probs, shifted_mask = response_log_probs(policy_logits, input_ids, response_mask)
    with torch.no_grad():
        reference_logits = reference_model(input_ids)
        if not isinstance(reference_logits, Tensor):
            raise ValueError("reference model must return logits when called without targets")
        reference_log_probs, reference_mask = response_log_probs(
            reference_logits, input_ids, response_mask
        )
    if not torch.equal(shifted_mask, reference_mask):
        raise ValueError("policy and reference response masks differ")
    result = grpo_loss(
        current_log_probs,
        old_policy_log_probs,
        reference_log_probs,
        advantages,
        shifted_mask,
        clip_epsilon=clip_epsilon,
        kl_coefficient=kl_coefficient,
    )
    optimizer.zero_grad(set_to_none=True)
    result.loss.backward()
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_grad_norm)
    optimizer.step()
    return result