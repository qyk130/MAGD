"""Crossover operators for MAGD (thesis §3.2, §3.6).

Provides:
- cross_with_mask   : FOS-element crossover (Algorithm 3.1 / CROSSWITHMASK)
- uniform_crossover : baseline — each weight from either parent with p=0.5
- gsbx_crossover    : gradient-guided SBX (thesis §3.2.2)
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.network import FeedForwardNet


# ------------------------------------------------------------------
# FOS-element crossover (thesis Algorithm 3.1 — CROSSWITHMASK)
# ------------------------------------------------------------------

def cross_with_mask(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
    mask_indices: Sequence[int],
) -> FeedForwardNet:
    """Copy *p0*, then overwrite positions in *mask_indices* with *p1*'s weights.

    Parameters
    ----------
    p0 : parent network (base).
    p1 : donor network (source for masked positions).
    mask_indices : flat weight indices to take from p1.

    Returns
    -------
    New FeedForwardNet with mixed weights.
    """
    offspring = p0.clone()
    idx = torch.tensor(list(mask_indices), dtype=torch.long, device=next(p0.parameters()).device)
    if idx.numel() > 0:
        w_child = offspring.get_weights()   # copy of p0 weights
        w1 = p1.get_weights()
        w_child[idx] = w1[idx]
        offspring.set_weights(w_child)
    return offspring


# ------------------------------------------------------------------
# Uniform crossover (baseline)
# ------------------------------------------------------------------

def uniform_crossover(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
) -> FeedForwardNet:
    """Each weight independently inherited from p0 or p1 with prob 0.5.

    Returns
    -------
    New FeedForwardNet.
    """
    offspring = p0.clone()
    w0 = p0.get_weights()
    w1 = p1.get_weights()
    mask = torch.rand(w0.shape, device=w0.device) < 0.5
    w_child = torch.where(mask, w1, w0)
    offspring.set_weights(w_child)
    return offspring


# ------------------------------------------------------------------
# Gradient-guided SBX (thesis §3.2.2)
# ------------------------------------------------------------------

def _sbx_beta(mu: torch.Tensor, eta: float) -> torch.Tensor:
    """Compute SBX spread factor beta from uniform samples mu.

    beta = (2*mu)^(1/(eta+1))        if mu <= 0.5
    beta = (1/(2*(1-mu)))^(1/(eta+1)) if mu > 0.5
    """
    exp = 1.0 / (eta + 1.0)
    beta = torch.where(
        mu <= 0.5,
        (2.0 * mu).pow(exp),
        (1.0 / (2.0 * (1.0 - mu.clamp(max=1.0 - 1e-8)))).pow(exp),
    )
    return beta


def gsbx_crossover(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
    eta: float = 20.0,
) -> FeedForwardNet:
    """Gradient-guided Simulated Binary Crossover (thesis §3.2.2).

    Uses gradient signs to bias the SBX distribution toward the
    gradient-descent direction for each parent.  The offspring is
    produced as a perturbation of *p0* (first parent), consistent
    with the optimal-mixing framework.

    Parameters
    ----------
    p0 : first parent (the one being updated in OM).
    p1 : second parent / donor.
    data, labels : batch for gradient estimation.
    eta : distribution index (higher = offspring closer to parents).

    Returns
    -------
    New FeedForwardNet — a single child biased toward p0.
    """
    x1 = p0.get_weights().detach().clone().requires_grad_(False)
    x2 = p1.get_weights().detach().clone().requires_grad_(False)

    # --- Estimate gradient for p0 ---
    g = _estimate_gradient(p0, data, labels)
    # Non-finite gradient entries (from saturating activations / full-dataset
    # forward overflow) fall through to the uniform-mu branch rather than
    # biasing the SBX sampling toward a garbage direction.
    g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Sample mu guided by gradient ---
    # Child displacement: c1 - x1 = 0.5*(beta-1)*diff, diff = x1-x2.
    # For -g direction: sign(beta-1) = -sign(g*diff).
    #   g*diff > 0  → beta < 1 → mu ∈ [0, 0.5]   (child interpolates toward p1)
    #   g*diff < 0  → beta > 1 → mu ∈ (0.5, 1]   (child extrapolates beyond p0)
    #   g*diff == 0 → uniform [0, 1]
    diff = x1 - x2
    mu = torch.empty_like(x1)

    gt_mask = (g * diff) > 0
    lt_mask = (g * diff) < 0
    eq_mask = ~gt_mask & ~lt_mask

    # Sample from the appropriate half-ranges
    mu[gt_mask] = torch.rand(int(gt_mask.sum()), device=x1.device) * 0.5       # [0, 0.5]
    mu[lt_mask] = 0.5 + torch.rand(int(lt_mask.sum()), device=x1.device) * 0.5 # (0.5, 1]
    mu[eq_mask] = torch.rand(int(eq_mask.sum()), device=x1.device)             # [0, 1]

    beta = _sbx_beta(mu, eta)

    # SBX child 1:  c1 = (1+beta)/2 * x1 + (1-beta)/2 * x2
    w_child = 0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
    # If either parent carried a NaN/Inf weight (e.g. from a prior blow-up)
    # or the combination overflowed, fall back to p0's weight at that
    # position rather than propagating non-finite values into metrics and
    # downstream training.
    bad = ~torch.isfinite(w_child)
    if bad.any():
        w_child = torch.where(bad, x1, w_child)

    offspring = p0.clone()
    offspring.set_weights(w_child)
    return offspring


def _estimate_gradient(
    net: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return a flat gradient vector for *net*'s weights.

    Reuses the gradient left over from *net*'s most recent training
    backward pass when one is available.  That grad was computed on a
    minibatch under the same bf16-autocast regime as training, so it's
    both free to obtain and numerically consistent — no full-dataset
    fp32 forward pass required.

    Only falls back to a fresh minibatch forward+backward when no
    stored grad exists (e.g. a freshly-created network).  The fallback
    uses autocast + a bounded minibatch, mirroring the training path.
    """
    existing = [p.grad for p in net.parameters()]
    if all(g is not None for g in existing):
        return torch.cat([g.detach().flatten() for g in existing])

    # Fallback: one minibatch pass (matches training stability).
    net.zero_grad()
    device = data.device
    use_amp = device.type == "cuda"
    n_total = data.size(0)
    batch = min(256, n_total)
    idx = torch.randperm(n_total, device=device)[:batch]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        preds = net(data[idx])
        loss = net.get_loss_fn()(preds, labels[idx])
    loss.backward()
    return torch.cat([p.grad.detach().flatten() for p in net.parameters()])
