"""Algorithm 3.6 — Recombinative Optimal Estimation Mixing (thesis §3.6.1).

For each FOS element, creates a crossover offspring, rollout-tunes it with
high-LR SGD to estimate quality, then fine-tunes the single best offspring
with low-LR SGD.  The offspring replaces the parent only if strictly better.

Adaptive LR: only finetune LR adapts. Rollout LR is always 2× the current
finetune LR. LR is adapted once per call (= once per generation per individual).
An epoch is disruptive if its average loss exceeds the previous epoch's average
loss. LR increases when >= 60% of comparable finetune epochs are non-disruptive;
decreases otherwise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from src.network import FeedForwardNet
from src.crossover import cross_with_mask

logger = logging.getLogger(__name__)


@dataclass
class ROEMConfig:
    """Hyperparameters for ROEM (thesis §3.6.3)."""

    rollout_epochs: int = 5
    rollout_lr: float = 0.1
    finetune_epochs: int = 100
    finetune_lr: float = 0.01
    batch_size: int = 64
    weight_decay: float = 0.0  # L2 regularization

    # Acceptance
    force_accept: bool = False  # always replace parent with best offspring

    # Adaptive LR
    adaptive_lr: bool = False          # adapt rollout LR each generation (outcome-based)
    adaptive_finetune_lr: bool = False  # adapt finetune LR each generation (batch-based)
    lr_min: float = 0.00001
    lr_max: float = 100.0
    lr_increase: float = 1.05
    lr_decrease: float = 0.95

    # Fitness metric: "neg_loss" (higher = less loss) or "accuracy"
    fitness_metric: str = "neg_loss"

    # AdamW rollout/finetune (alternative to SGD)
    # When enabled, both rollout and fine-tune phases use AdamW instead of SGD.
    use_adamw: bool = False
    # Transfer exp_avg_sq (second moment) from parent's optimizer state to offspring.
    # Acts as a per-weight adaptive learning rate warm-start.
    transfer_second_moment: bool = True
    # Also transfer exp_avg (first moment/momentum) from parent to offspring.
    # Only used when transfer_second_moment is True.
    transfer_first_moment: bool = False
    # Per-phase LRs for AdamW (SGD LRs are usually too large for AdamW).
    adamw_rollout_lr: float = 1e-3
    adamw_finetune_lr: float = 1e-4


@dataclass
class ROEMResult:
    """Return value from a single ROEM call."""

    offspring: FeedForwardNet
    evals_used: int
    rollout_fitness: float  # best fitness after Phase 1 (crossover + rollout)
    parent_fitness: float  # parent fitness before crossover
    n_improved: int  # FOS elements where post-rollout fitness < parent
    n_fos_tried: int  # total FOS elements tried
    rollout_lr: float = 0.0   # adapted rollout LR (for per-individual tracking)
    finetune_lr: float = 0.0  # adapted finetune LR (for per-individual tracking)
    avg_crossover_loss: float = 0.0  # avg fitness increase after crossover (before rollout)
    avg_crossover_weight_delta: float = 0.0  # avg sum(|Δw|) over FOS elements (pre-rollout)
    avg_crossover_per_weight_delta: float = 0.0  # avg |Δw| per changed weight, over FOS elements (pre-rollout)
    # AdamW optimizer state of the accepted offspring (CPU tensors).
    # None when using SGD or when no offspring was produced.
    opt_state: dict | None = None


def _cpu_opt_state(state_dict: dict) -> dict:
    """Return a copy of an optimizer state_dict with all tensors moved to CPU."""
    result: dict = {"state": {}, "param_groups": state_dict.get("param_groups", [])}
    for k, v in state_dict.get("state", {}).items():
        result["state"][k] = {
            sk: sv.cpu() if isinstance(sv, torch.Tensor) else sv
            for sk, sv in v.items()
        }
    return result


def _seed_adamw_state(
    optimizer: torch.optim.AdamW,
    parent_state: dict,
    transfer_second_moment: bool,
    transfer_first_moment: bool,
) -> None:
    """Seed an AdamW optimizer's moment buffers from a parent's state_dict.

    For each moment, either copies the parent's value or resets to zeros —
    never leaves a moment absent.  This is important because AdamW only
    auto-initialises state when the state dict is completely empty; partial
    population would cause KeyErrors on the first step.
    """
    src = parent_state.get("state", {})
    if not src:
        return
    # Flatten parameters in the same order optimizer.state_dict() uses.
    params = [p for group in optimizer.param_groups for p in group["params"]]
    for i, p in enumerate(params):
        if i not in src:
            continue
        s = src[i]
        dst = optimizer.state[p]  # empty dict for a fresh optimizer
        if "step" in s:
            dst["step"] = s["step"]
        # Second moment: transfer or reset to zero
        if transfer_second_moment and "exp_avg_sq" in s:
            dst["exp_avg_sq"] = s["exp_avg_sq"].to(p.device).clone()
        else:
            dst["exp_avg_sq"] = torch.zeros_like(p)
        # First moment: transfer or reset to zero
        if transfer_first_moment and "exp_avg" in s:
            dst["exp_avg"] = s["exp_avg"].to(p.device).clone()
        else:
            dst["exp_avg"] = torch.zeros_like(p)


def _train_adamw_tracked(
    net: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float = 0.01,
    initial_opt_state: dict | None = None,
    transfer_second_moment: bool = True,
    transfer_first_moment: bool = False,
) -> tuple[int, int, int, dict]:
    """Train with fixed-LR AdamW, optionally seeded from a parent's moments.

    Returns (evals_used, n_non_disruptive, n_epochs, optimizer_state_dict).
    An epoch is disruptive if its average loss exceeds the previous epoch's average loss.
    """
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    if initial_opt_state is not None:
        _seed_adamw_state(optimizer, initial_opt_state, transfer_second_moment, transfer_first_moment)

    loss_fn = net.get_loss_fn()
    n = data.size(0)
    device = data.device
    use_amp = device.type == "cuda"
    evals = 0
    n_disruptive = 0
    prev_epoch_loss: float | None = None

    for epoch in range(epochs):
        net.advance_dropout()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                preds = net(data[idx])
                loss = loss_fn(preds, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        evals += 1
        avg_loss = epoch_loss / n_batches
        if prev_epoch_loss is not None and avg_loss > prev_epoch_loss:
            n_disruptive += 1
        prev_epoch_loss = avg_loss

    net.eval()
    # First epoch has no prior to compare against, so comparable epochs = epochs - 1.
    comparable = max(epochs - 1, 0)
    return evals, comparable - n_disruptive, comparable, optimizer.state_dict()


def _train_sgd_tracked(
    net: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float = 0.0,
) -> tuple[int, int, int]:
    """Train with fixed-LR SGD, tracking per-epoch disruption.

    Returns (evals_used, n_non_disruptive, n_epochs).
    An epoch is disruptive if its average loss exceeds the previous epoch's average loss.
    """
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = net.get_loss_fn()
    n = data.size(0)
    device = data.device
    use_amp = device.type == "cuda"
    evals = 0
    n_disruptive = 0
    prev_epoch_loss: float | None = None

    for epoch in range(epochs):
        net.advance_dropout()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                preds = net(data[idx])
                loss = loss_fn(preds, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        evals += 1
        avg_loss = epoch_loss / n_batches
        if prev_epoch_loss is not None and avg_loss > prev_epoch_loss:
            n_disruptive += 1
        prev_epoch_loss = avg_loss

    net.eval()
    # First epoch has no prior to compare against, so comparable epochs = epochs - 1.
    comparable = max(epochs - 1, 0)
    return evals, comparable - n_disruptive, comparable


def roem(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
    fos: list[list[int]],
    data: torch.Tensor,
    labels: torch.Tensor,
    config: ROEMConfig | None = None,
    val_data: torch.Tensor | None = None,
    val_labels: torch.Tensor | None = None,
    rollout_lr: float | None = None,
    finetune_lr: float | None = None,
    p0_opt_state: dict | None = None,
    crossover_fn: Callable[[FeedForwardNet, FeedForwardNet, list[int]], FeedForwardNet] | None = None,
) -> ROEMResult:
    """Recombinative Optimal Estimation Mixing (Algorithm 3.6).

    Parameters
    ----------
    p0 : parent network.
    p1 : donor network.
    fos : Family of Subsets — each element is a list of flat weight indices.
    data : training data, shape (N, input_dim).
    labels : training labels, shape (N, output_dim).
    config : ROEM hyperparameters (defaults to thesis values).
    val_data : optional validation data for fitness evaluation.
    val_labels : optional validation labels for fitness evaluation.
    rollout_lr : per-individual rollout LR override (None = use config default).
    finetune_lr : per-individual finetune LR override (None = use config default).
    p0_opt_state : CPU optimizer state_dict from the previous ROEM call for
        this individual (only used when config.use_adamw is True).  Moments are
        seeded into each offspring's optimizer before rollout tuning.
    crossover_fn : crossover operator with signature (p0, p1, fi) -> offspring.
        Defaults to cross_with_mask.  The fi argument (FOS element indices) is
        passed for interface uniformity; operators like gSBX may ignore it.

    Returns
    -------
    ROEMResult with offspring, evals_used, rollout_fitness, adapted LRs, and
    (when use_adamw=True) the accepted offspring's optimizer state on CPU.
    """
    if config is None:
        config = ROEMConfig()

    _crossover = crossover_fn if crossover_fn is not None else cross_with_mask

    cur_finetune_lr = finetune_lr if finetune_lr is not None else (
        config.adamw_finetune_lr if config.use_adamw else config.finetune_lr
    )
    # Rollout LR is always 2x finetune LR; only finetune LR adapts.
    cur_rollout_lr = 2.0 * cur_finetune_lr

    # Fitness is evaluated on validation data when provided, else train data
    eval_data = val_data if val_data is not None else data
    eval_labels = val_labels if val_labels is not None else labels

    total_evals = 0

    # Evaluate parent fitness (counts toward budget)
    p0_fitness = p0.fitness(eval_data, eval_labels, config.fitness_metric)
    total_evals += 1  # one full dataset evaluation

    # --- Phase 1: try each FOS element, rollout-tune, track best ---
    best_offspring: FeedForwardNet | None = None
    best_fitness = float("-inf")  # higher is better (accuracy)
    best_opt_state: dict | None = None  # optimizer state of best offspring (AdamW only)
    n_improved = 0  # FOS elements where rollout beat parent (used for rollout LR adaptation)

    crossover_losses: list[float] = []
    crossover_weight_deltas: list[float] = []
    crossover_per_weight_deltas: list[float] = []
    p0_weights = p0.get_weights()  # flat tensor, computed once

    for fi in fos:
        offspring = _crossover(p0, p1, fi)

        # Weight change magnitudes induced by crossover alone (before rollout)
        delta = (offspring.get_weights() - p0_weights).abs()
        crossover_weight_deltas.append(delta.sum().item())
        changed = delta[delta > 0]
        crossover_per_weight_deltas.append(changed.mean().item() if changed.numel() > 0 else 0.0)

        # Measure crossover damage (before rollout) — not counted toward budget
        post_cross_fitness = offspring.fitness(eval_data, eval_labels, config.fitness_metric)
        crossover_losses.append(post_cross_fitness - p0_fitness)

        # Rollout tuning
        offspring_opt_state: dict | None = None
        if config.use_adamw:
            evals, _, _, offspring_opt_state = _train_adamw_tracked(
                offspring, data, labels,
                epochs=config.rollout_epochs,
                lr=cur_rollout_lr,
                batch_size=config.batch_size,
                weight_decay=config.weight_decay,
                initial_opt_state=p0_opt_state,
                transfer_second_moment=config.transfer_second_moment,
                transfer_first_moment=config.transfer_first_moment,
            )
        else:
            evals = offspring.train_sgd(
                data, labels,
                epochs=config.rollout_epochs,
                lr=cur_rollout_lr,
                batch_size=config.batch_size,
                weight_decay=config.weight_decay,
            )
        total_evals += evals

        # Evaluate fitness after rollout (on validation data)
        fitness = offspring.fitness(eval_data, eval_labels, config.fitness_metric)
        total_evals += 1  # one full dataset evaluation

        if fitness > p0_fitness:
            n_improved += 1

        if fitness > best_fitness:
            if best_offspring is not None:
                del best_offspring
            best_fitness = fitness
            best_offspring = offspring
            best_opt_state = offspring_opt_state
        else:
            del offspring

    rollout_best = best_fitness  # best fitness after crossover + rollout (pre-finetune)

    # --- Phase 2: fine-tune the single best offspring ---
    ft_n_improved = 0
    ft_n_total = 0
    if best_offspring is not None:
        if config.use_adamw:
            # Seed fine-tune optimizer from rollout state (carries over second/first moments)
            evals, ft_n_improved, ft_n_total, best_opt_state = _train_adamw_tracked(
                best_offspring, data, labels,
                epochs=config.finetune_epochs,
                lr=cur_finetune_lr,
                batch_size=config.batch_size,
                weight_decay=config.weight_decay,
                initial_opt_state=best_opt_state,
                transfer_second_moment=config.transfer_second_moment,
                transfer_first_moment=config.transfer_first_moment,
            )
        elif config.adaptive_finetune_lr:
            evals, ft_n_improved, ft_n_total = _train_sgd_tracked(
                best_offspring, data, labels,
                epochs=config.finetune_epochs,
                lr=cur_finetune_lr,
                batch_size=config.batch_size,
                weight_decay=config.weight_decay,
            )
        else:
            evals = best_offspring.train_sgd(
                data, labels,
                epochs=config.finetune_epochs,
                lr=cur_finetune_lr,
                batch_size=config.batch_size,
                weight_decay=config.weight_decay,
            )
        total_evals += evals

        # Re-evaluate after fine-tuning (on validation data)
        best_fitness = best_offspring.fitness(eval_data, eval_labels, config.fitness_metric)
        total_evals += 1  # one full dataset evaluation

    # --- Adapt LR once per ROEM call (once per generation per individual) ---
    # Finetune: batch-based — 3-batch moving average of loss deltas
    if config.adaptive_finetune_lr and ft_n_total > 0:
        if ft_n_improved / ft_n_total >= 0.6:
            cur_finetune_lr = min(cur_finetune_lr * config.lr_increase, config.lr_max)
        else:
            cur_finetune_lr = max(cur_finetune_lr * config.lr_decrease, config.lr_min)
        cur_rollout_lr = 2.0 * cur_finetune_lr

    avg_cross_loss = sum(crossover_losses) / len(crossover_losses) if crossover_losses else 0.0
    avg_weight_delta = (
        sum(crossover_weight_deltas) / len(crossover_weight_deltas)
        if crossover_weight_deltas else 0.0
    )
    avg_per_weight_delta = (
        sum(crossover_per_weight_deltas) / len(crossover_per_weight_deltas)
        if crossover_per_weight_deltas else 0.0
    )

    # --- Phase 3: accept or reject offspring ---
    accept = best_offspring is not None and (
        config.force_accept or best_fitness > p0_fitness
    )
    if accept:
        logger.debug(
            "ROEM accepted: parent=%.6f → offspring=%.6f (%d FOS elements)  "
            "xloss=%.6f  xΔw=%.4f  xΔw/w=%.6f",
            p0_fitness, best_fitness, len(fos),
            avg_cross_loss, avg_weight_delta, avg_per_weight_delta,
        )
        # Move optimizer state to CPU once here, before long-term storage.
        cpu_state = _cpu_opt_state(best_opt_state) if best_opt_state is not None else None
        return ROEMResult(best_offspring, total_evals, rollout_best,
                          p0_fitness, n_improved, len(fos),
                          cur_rollout_lr, cur_finetune_lr, avg_cross_loss,
                          avg_weight_delta, avg_per_weight_delta, opt_state=cpu_state)

    logger.debug(
        "ROEM rejected: parent=%.6f, best offspring=%.6f  "
        "xloss=%.6f  xΔw=%.4f  xΔw/w=%.6f",
        p0_fitness, best_fitness,
        avg_cross_loss, avg_weight_delta, avg_per_weight_delta,
    )
    # Rejection: return parent unchanged; no meaningful opt state to propagate
    return ROEMResult(p0, total_evals, rollout_best,
                      p0_fitness, n_improved, len(fos),
                      cur_rollout_lr, cur_finetune_lr, avg_cross_loss,
                      avg_weight_delta, avg_per_weight_delta, opt_state=p0_opt_state)
