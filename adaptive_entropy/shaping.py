"""Adaptive Entropy-Sparing (AES)."""

import torch
from torch import Tensor


def group_scaling(lengths: Tensor, correct: Tensor) -> tuple[Tensor, Tensor]:
    """Compute T_ref and eta for rows of G completions. T_ref is zero if none is correct."""
    t_ref = lengths.float().masked_fill(~correct, torch.inf).amin(dim=1, keepdim=True)
    t_ref = t_ref.masked_fill(~correct.any(dim=1, keepdim=True), 0)
    overlong = correct & (lengths > t_ref)

    # Keep near-equal excess lengths distinct through min-max normalization.
    delta = (lengths - t_ref).double() / t_ref.clamp_min(1)
    delta_max = delta.masked_fill(~overlong, 0).amax(dim=1, keepdim=True)
    delta_min = torch.where(overlong, delta, delta_max).amin(dim=1, keepdim=True)
    eta = (delta - delta_min) / (delta_max - delta_min + 1e-8)
    eta = torch.where(delta_max == delta_min, 1.0, eta)
    return t_ref, eta.float().masked_fill(~overlong, 0)


def shape_advantages(
    advantages: Tensor,
    entropies: Tensor,
    completion_mask: Tensor,
    t_ref: Tensor,
    eta: Tensor,
    beta_aes: float,
    q: float,
) -> Tensor:
    """Turn one GRPO advantage per completion into fixed token advantages."""
    entropy = entropies.float().masked_fill(~completion_mask.bool(), torch.nan)
    gamma = torch.nanquantile(entropy, q, dim=1, keepdim=True)
    t = completion_mask.cumsum(dim=1)
    t_ref = t_ref[:, None]
    lambda_t = torch.log1p((t - t_ref).clamp_min(0) / t_ref.clamp_min(1))
    penalty = beta_aes * eta[:, None] * lambda_t
    return advantages[:, None] - torch.where(entropy >= gamma, penalty, 0.0)
