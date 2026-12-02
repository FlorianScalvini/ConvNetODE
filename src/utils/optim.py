"""
StableAdamW: AdamW with AdaFactor-style per-tensor update clipping.

Reference: Wortsman et al., "Stable and low-precision training for
large-scale vision-language models" (NeurIPS 2023), Algorithm 1.

Loss spikes happen when a parameter's second-moment estimate ``v`` is
out of date (too small) compared to a sudden new gradient — e.g. when the
Jacobian barrier switches on. For each tensor we compute

    RMS_t = sqrt( mean( g_t^2 / max(v_hat_t, eps^2) ) )

and divide that tensor's learning rate by ``max(1, RMS_t)``. When ``v`` is
up to date, RMS_t ≈ 1 and the update is exactly AdamW.

Author : Florian Scalvini
"""

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


class StableAdamW(Optimizer):
    """AdamW + per-tensor update clipping (decoupled weight decay)."""

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-7,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Diagnostics of the last step (read by the Lightning module for logging).
        factors: list[float] = []

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps, wd, lr = group["eps"], group["weight_decay"], group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("StableAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]

                m.lerp_(g, 1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                bc1 = 1 - beta1 ** t
                bc2 = 1 - beta2 ** t
                v_hat = v / bc2

                # Update clipping: RMS of g^2 / v_hat over the tensor.
                rms = (g.pow(2) / v_hat.clamp_min(eps * eps)).mean().sqrt().item()
                factor = 1.0 / max(1.0, rms)
                factors.append(factor)
                lr_t = lr * factor

                if wd != 0:
                    p.mul_(1 - lr_t * wd)
                denom = v_hat.sqrt_().add_(eps)
                p.addcdiv_(m, denom, value=-lr_t / bc1)

        if factors:
            # min factor: strongest clipping (1.0 = no clipping anywhere);
            # clipped_frac: fraction of tensors whose lr was reduced.
            self.last_clip_min_factor = min(factors)
            self.last_clipped_frac = sum(f < 1.0 for f in factors) / len(factors)
        return loss
