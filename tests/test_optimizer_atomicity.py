from __future__ import annotations

import math

import torch

from brainlab.train.train import atomic_optimizer_step


def test_all_optimizers_step_when_every_gradient_is_finite() -> None:
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizers = [
        torch.optim.SGD([left], lr=0.1),
        torch.optim.SGD([right], lr=0.1),
    ]
    scaler = torch.amp.GradScaler("cpu", enabled=True)

    scaler.scale(left * 2.0 + right * 3.0).backward()
    applied, grad_norm = atomic_optimizer_step([left, right], optimizers, scaler, 100.0)

    assert applied
    assert math.isclose(grad_norm, math.sqrt(13.0), rel_tol=1e-6)
    assert torch.allclose(left, torch.tensor(0.8), atol=1e-6)
    assert torch.allclose(right, torch.tensor(1.7), atol=1e-6)


def test_one_nonfinite_gradient_skips_every_optimizer() -> None:
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizers = [
        torch.optim.SGD([left], lr=0.1),
        torch.optim.SGD([right], lr=0.1),
    ]
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    initial_scale = scaler.get_scale()

    scaler.scale(left + right).backward()
    assert left.grad is not None and right.grad is not None
    right.grad.fill_(float("inf"))

    applied, grad_norm = atomic_optimizer_step([left, right], optimizers, scaler, 100.0)

    assert not applied
    assert math.isinf(grad_norm)
    assert torch.equal(left.detach(), torch.tensor(1.0))
    assert torch.equal(right.detach(), torch.tensor(2.0))
    assert scaler.get_scale() < initial_scale
    assert all(not optimizer.state for optimizer in optimizers)


def test_disabled_scaler_still_skips_all_groups_on_nonfinite_gradients() -> None:
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizers = [
        torch.optim.SGD([left], lr=0.1),
        torch.optim.SGD([right], lr=0.1),
    ]
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    (left + right).backward()
    assert right.grad is not None
    right.grad.fill_(float("nan"))

    applied, _ = atomic_optimizer_step([left, right], optimizers, scaler, 100.0)

    assert not applied
    assert torch.equal(left.detach(), torch.tensor(1.0))
    assert torch.equal(right.detach(), torch.tensor(2.0))
