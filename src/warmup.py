"""Shared population warmup routine.

Pre-trains each individual in a population with AdamW for
`warmup_epochs` epochs, in rounds of 100 epochs.  After each round the
best individual is evaluated on (val, test) for logging.  Optionally
prunes with EMP after the final round.

Used by both the MAGD main loop (magd.py) and the baseline crossover
experiments (experiment.py) so they share identical training
semantics: AdamW @ 1e-3, gradient clipping at norm 5.0, and
neuron-dropout advancement per epoch.
"""

from __future__ import annotations

import logging

import torch

from src.population import Population

logger = logging.getLogger(__name__)


def warmup_population(
    pop: Population,
    warmup_epochs: int,
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    eval_data: torch.Tensor,
    eval_labels: torch.Tensor,
    *,
    batch_size: int,
    weight_decay: float,
    fitness_metric: str,
    warmup_prune: bool = True,
    test_data: torch.Tensor | None = None,
    test_labels: torch.Tensor | None = None,
) -> list[dict]:
    """Run population warmup and return per-round history entries.

    Parameters
    ----------
    pop : population to train in place.
    warmup_epochs : total epochs per individual (must be a multiple of 100).
    train_data, train_labels : training batch source (labels may be smoothed).
    eval_data, eval_labels : used to pick and evaluate the best individual.
    batch_size, weight_decay : AdamW settings.
    fitness_metric : "neg_loss" or "accuracy" — used for best-individual selection.
    warmup_prune : apply EMP pruning after the final round.
    test_data, test_labels : optional, included in each round's history entry.

    Returns
    -------
    list of dicts, one per round plus an initial entry at evals_used=0.
    Keys: evals_used, val_fitness, val_accuracy, test_fitness, test_accuracy.
    Caller is responsible for appending these to its own history list.

    Side effects
    ------------
    Updates pop.evals_used and (if warmup_prune) calls prune_emp on each
    individual.  Logs progress via module logger.
    """
    if warmup_epochs <= 0:
        return []

    device = next(pop[0].parameters()).device
    use_amp = device.type == "cuda"
    n = train_data.size(0)
    n_rounds = warmup_epochs // 100

    logger.info(
        "Warming up %d individuals with AdamW for %d epochs...",
        len(pop), warmup_epochs,
    )

    history: list[dict] = []

    def _best_round_entry(evals_used: int) -> dict:
        # Select best individual by fitness_metric (higher is better);
        # record raw loss (from evaluate(), positive) so val/test/train
        # entries are on the same scale regardless of loss_type.
        best_i = max(
            range(len(pop)),
            key=lambda i: pop[i].fitness(eval_data, eval_labels, fitness_metric),
        )
        best_net = pop[best_i]
        v_loss = best_net.evaluate(eval_data, eval_labels)
        v_acc = best_net.accuracy(eval_data, eval_labels)
        t_loss = best_net.evaluate(test_data, test_labels) if test_data is not None else None
        t_acc = best_net.accuracy(test_data, test_labels) if test_data is not None else None
        logger.info(
            "  warmup  round=%d  best_ind=%d  best_val=%.6f/%.4f",
            max(evals_used // (100 * len(pop)), 0), best_i, v_loss, v_acc,
        )
        return {
            "evals_used": evals_used,
            "val_fitness": v_loss,
            "val_accuracy": v_acc,
            "test_fitness": t_loss,
            "test_accuracy": t_acc,
        }

    # Initial (untrained) population at eval 0
    history.append(_best_round_entry(0))

    opts = [
        torch.optim.AdamW(pop[i].parameters(), lr=1e-3, weight_decay=weight_decay)
        for i in range(len(pop))
    ]
    for rnd in range(n_rounds):
        for i in range(len(pop)):
            net = pop[i]
            net.train()
            loss_fn = net.get_loss_fn()
            for _ in range(100):
                net.advance_dropout()
                perm = torch.randperm(n, device=device)
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    opts[i].zero_grad()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        preds = net(train_data[idx])
                        loss = loss_fn(preds, train_labels[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                    opts[i].step()
            net.eval()
        evals_so_far = (rnd + 1) * 100 * len(pop)
        history.append(_best_round_entry(evals_so_far))

    for opt in opts:
        del opt
    pop.evals_used += warmup_epochs * len(pop)
    logger.info("Warmup done, evals_used=%d", pop.evals_used)

    if warmup_prune:
        for i in range(len(pop)):
            info = pop[i].prune_emp()
            total_kept = sum(neff for neff, _ in info.values())
            total_params = sum(tot for _, tot in info.values())
            logger.info(
                "  EMP prune individual %d: kept %d/%d params (%.1f%%)",
                i, total_kept, total_params,
                100.0 * total_kept / total_params if total_params > 0 else 100.0,
            )

    return history
