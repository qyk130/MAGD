"""Modularity-based Linkage Model Assisted Gradient Descent — main EA loop.

For each individual in the population:
  1. Select a donor via rank-proportional selection
  2. Optionally align donor neurons (Git Re-Basin weight matching)
  3. Build neuron-level proximity graph (neurons=vertices, |w_avg|=edges)
  4. Run Leiden community detection → FOS (weight-index masks)
  5. Apply ROEM (Algorithm 3.6): try each FOS element, rollout-tune,
     pick best, fine-tune, accept only if better
  6. Track evaluation budget
"""

from __future__ import annotations

import gc
import logging
import random
from dataclasses import dataclass

import torch
import torch.nn as nn

from src.config import MAGDConfig
from src.network import FeedForwardNet
from src.population import (
    Population,
    create_population,
    rank_proportional_selection,
)
from src.neuron_similarity import (
    activation_similarity_rearrange,
    rebasin_rearrange,
    layer_normalize,
)
from src.weight_proximity import build_neuron_graph
from src.community_detection import build_fos_from_neuron_graph
from src.roem import roem, ROEMResult
from src.warmup import warmup_population

logger = logging.getLogger(__name__)


@torch.no_grad()
def _ensemble_evaluate(
    pop: "Population",
    data: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate the population ensemble via averaged predictions.

    Returns (loss, accuracy).
    """
    loss_type = pop[0].loss_type
    chunk = pop[0].eval_batch_size
    n = data.size(0)
    loss_fn = nn.CrossEntropyLoss() if loss_type == "ce" else nn.MSELoss()
    total_loss = 0.0
    total_correct = 0.0

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        chunk_x = data[start:end]
        chunk_y = labels[start:end]
        avg_preds = torch.zeros(end - start, chunk_y.shape[1], device=data.device)
        for idx in range(len(pop)):
            avg_preds += pop[idx](chunk_x)
        avg_preds /= len(pop)
        total_loss += loss_fn(avg_preds, chunk_y.argmax(dim=1) if loss_type == "ce" else chunk_y).item() * (end - start)
        if labels.shape[1] > 1:
            total_correct += (avg_preds.argmax(dim=1) == chunk_y.argmax(dim=1)).sum().item()
        else:
            total_correct += ((avg_preds >= 0.0).float() == chunk_y).all(dim=1).sum().item()

    return total_loss / n, total_correct / n


@dataclass
class GenerationStats:
    """Metrics snapshot at a point during evolution."""
    evals_used: int
    generation: int
    val_fitness: float           # val MSE of best individual (or train if no val)
    avg_fitness: float           # val MSE averaged over population
    cosine_similarity: float
    val_accuracy: float = 0.0   # val accuracy of best individual
    avg_rollout_fitness: float = 0.0  # mean best-of-FOS MSE after crossover+rollout
    train_fitness: float | None = None   # MSE on training set
    train_accuracy: float | None = None  # accuracy on training set
    test_fitness: float | None = None    # MSE on test set
    test_accuracy: float | None = None   # accuracy on test set
    rollout_lr: float = 0.0
    finetune_lr: float = 0.0
    recovery_rate: float = 0.0
    avg_n_communities: float = 0.0
    avg_community_size: float = 0.0
    avg_crossover_loss: float = 0.0
    avg_crossover_weight_delta: float = 0.0      # avg sum(|Δw|) per individual (crossover, pre-rollout)
    avg_crossover_per_weight_delta: float = 0.0  # avg |Δw| per changed weight (crossover, pre-rollout)
    avg_modularity: float = 0.0
    avg_donor_similarity: float = 0.0  # avg cosine similarity between parent and donor (post-alignment)
    boost_cos: float = 0.0  # pairwise cosine similarity of boosting weights
    ens_val_fitness: float | None = None
    ens_val_accuracy: float | None = None
    ens_train_fitness: float | None = None
    ens_train_accuracy: float | None = None
    ens_test_fitness: float | None = None
    ens_test_accuracy: float | None = None


def run_magd(
    data: torch.Tensor,
    labels: torch.Tensor,
    config: MAGDConfig | None = None,
    callback: callable | None = None,
    val_data: torch.Tensor | None = None,
    val_labels: torch.Tensor | None = None,
    test_data: torch.Tensor | None = None,
    test_labels: torch.Tensor | None = None,
) -> tuple[FeedForwardNet, list[GenerationStats]]:
    """Run the full MAGD algorithm (Algorithm 3.5).

    Parameters
    ----------
    data : training data, shape (N, input_dim).
    labels : training labels, shape (N, output_dim).
    config : algorithm configuration (defaults to thesis values).
    callback : optional function called with (population, stats) after
               each generation for external logging/early stopping.
               Return True from callback to stop early.
    val_data : optional validation data for fitness evaluation.
    val_labels : optional validation labels for fitness evaluation.
    test_data : optional test data for logging only (not counted toward budget).
    test_labels : optional test labels.

    Returns
    -------
    best : the best network found.
    history : list of GenerationStats snapshots.
    """
    if config is None:
        config = MAGDConfig()

    # Propagate adaptive LR flags → ROEMConfig (ProblemSpec is the source of truth)
    config.roem.adaptive_lr = config.adaptive_rollout_lr
    config.roem.adaptive_finetune_lr = config.adaptive_finetune_lr

    # Fitness is evaluated on validation data when provided, else train data
    eval_data = val_data if val_data is not None else data
    eval_labels = val_labels if val_labels is not None else labels

    # Label smoothing on training labels only
    eps = config.label_smoothing
    if eps > 0 and config.loss == "ce":
        K = labels.shape[1]
        data_labels = labels * (1 - eps - eps / (K - 1)) + eps / (K - 1)
    elif eps > 0 and config.loss == "bce":
        data_labels = labels * (1 - eps) + eps * 0.5
    else:
        data_labels = labels

    if config.seed is not None:
        torch.manual_seed(config.seed)
        random.seed(config.seed)

    # --- Initialise population (on same device as data) ---
    device = data.device
    pop = create_population(config.population_size, config.layer_sizes, device=device, init=config.init, loss=config.loss, batch_size=config.roem.batch_size, activation=config.activation)

    history: list[GenerationStats] = []

    # --- Set up neuron group dropout ---
    if config.neuron_dropout_groups > 0:
        for i in range(len(pop)):
            pop[i].setup_neuron_dropout(
                config.neuron_dropout_groups,
                n_drop=config.neuron_dropout_n_drop,
                seed=config.seed + i if config.seed is not None else None,
            )

    # --- Optional warmup: pre-train each individual with AdamW ---
    warmup_entries = warmup_population(
        pop,
        config.warmup_epochs,
        data, data_labels,
        eval_data, eval_labels,
        batch_size=config.roem.batch_size,
        weight_decay=config.roem.weight_decay,
        fitness_metric=config.roem.fitness_metric,
        warmup_prune=config.warmup_prune,
        test_data=test_data,
        test_labels=test_labels,
    )
    for entry in warmup_entries:
        history.append(GenerationStats(
            evals_used=entry["evals_used"],
            generation=0,
            val_fitness=entry["val_fitness"],
            avg_fitness=entry["val_fitness"],
            cosine_similarity=0.0,
            val_accuracy=entry["val_accuracy"],
            test_fitness=entry["test_fitness"],
            test_accuracy=entry["test_accuracy"],
        ))

    pop.evaluate_all(eval_data, eval_labels, config.roem.fitness_metric)

    generation = 0
    # Per-generation accumulators
    rollout_fitnesses: list[float] = []
    gen_n_improved = 0
    gen_n_fos_tried = 0
    gen_fos_counts: list[int] = []       # number of communities per individual
    gen_fos_sizes: list[int] = []        # individual community sizes
    gen_crossover_losses: list[float] = []        # avg crossover damage per individual
    gen_crossover_weight_deltas: list[float] = []      # avg sum(|Δw|) per individual
    gen_crossover_per_weight_deltas: list[float] = []  # avg |Δw| per changed weight
    gen_modularities: list[float] = []   # Leiden Q score per individual
    gen_donor_similarities: list[float] = []  # cosine sim(parent, donor) post-alignment

    # Per-individual adaptive LRs (seeded from the correct optimizer's LR)
    n_pop = config.population_size
    _init_rollout_lr = config.roem.adamw_rollout_lr if config.roem.use_adamw else config.roem.rollout_lr
    _init_finetune_lr = config.roem.adamw_finetune_lr if config.roem.use_adamw else config.roem.finetune_lr
    ind_rollout_lrs = [_init_rollout_lr] * n_pop
    ind_finetune_lrs = [_init_finetune_lr] * n_pop

    # Per-individual AdamW optimizer states (CPU tensors); only used when
    # config.roem.use_adamw is True.  None until the first ROEM call.
    ind_opt_states: list[dict | None] = [None] * n_pop

    # Per-individual boosting sample weights (uniform initially)
    n_train = data.size(0)
    sample_weights: list[torch.Tensor] | None = None
    if config.boosting:
        sample_weights = [torch.ones(n_train, device=device) for _ in range(n_pop)]

    def _log_generation() -> None:
        nonlocal rollout_fitnesses, gen_n_improved, gen_n_fos_tried, gen_fos_counts, gen_fos_sizes, gen_crossover_losses, gen_crossover_weight_deltas, gen_crossover_per_weight_deltas, gen_modularities, gen_donor_similarities
        best = pop.best_individual
        best_acc = best.accuracy(eval_data, eval_labels)
        avg_rollout = (
            sum(rollout_fitnesses) / len(rollout_fitnesses)
            if rollout_fitnesses else 0.0
        )
        rec_rate = gen_n_improved / gen_n_fos_tried if gen_n_fos_tried > 0 else 0.0
        avg_n_comm = sum(gen_fos_counts) / len(gen_fos_counts) if gen_fos_counts else 0.0
        avg_comm_size = sum(gen_fos_sizes) / len(gen_fos_sizes) if gen_fos_sizes else 0.0
        avg_cross_loss = sum(gen_crossover_losses) / len(gen_crossover_losses) if gen_crossover_losses else 0.0
        avg_xw_delta = sum(gen_crossover_weight_deltas) / len(gen_crossover_weight_deltas) if gen_crossover_weight_deltas else 0.0
        avg_xw_per = sum(gen_crossover_per_weight_deltas) / len(gen_crossover_per_weight_deltas) if gen_crossover_per_weight_deltas else 0.0
        avg_q = sum(gen_modularities) / len(gen_modularities) if gen_modularities else 0.0
        avg_donor_sim = sum(gen_donor_similarities) / len(gen_donor_similarities) if gen_donor_similarities else 0.0

        # Boosting distribution similarity
        b_cos = 0.0
        if sample_weights is not None and n_pop >= 2:
            sw = torch.stack(sample_weights)            # (n_pop, n_train)
            norms = sw.norm(dim=1, keepdim=True).clamp(min=1e-8)
            normed = sw / norms
            cos_mat = normed @ normed.t()               # (n_pop, n_pop)
            mask = torch.triu(torch.ones(n_pop, n_pop, dtype=torch.bool, device=device), diagonal=1)
            b_cos = cos_mat[mask].mean().item()

        # Best individual evaluation (not counted toward budget)
        tr_fitness = best.evaluate(data, labels)
        tr_accuracy = best.accuracy(data, labels)
        val_loss = best.evaluate(eval_data, eval_labels)
        t_fitness, t_accuracy = None, None
        if test_data is not None:
            t_fitness = best.evaluate(test_data, test_labels)
            t_accuracy = best.accuracy(test_data, test_labels)

        # Ensemble evaluation (when boosting)
        ens_val_f, ens_val_a = None, None
        ens_tr_f, ens_tr_a = None, None
        ens_t_f, ens_t_a = None, None
        if sample_weights is not None:
            ens_val_f, ens_val_a = _ensemble_evaluate(pop, eval_data, eval_labels)
            ens_tr_f, ens_tr_a = _ensemble_evaluate(pop, data, labels)
            if test_data is not None:
                ens_t_f, ens_t_a = _ensemble_evaluate(pop, test_data, test_labels)

        stats = GenerationStats(
            evals_used=pop.evals_used,
            generation=generation,
            val_fitness=val_loss,
            avg_fitness=pop.avg_fitness,
            cosine_similarity=pop.pairwise_cosine_similarity(),
            val_accuracy=best_acc,
            avg_rollout_fitness=avg_rollout,
            train_fitness=tr_fitness,
            train_accuracy=tr_accuracy,
            test_fitness=t_fitness,
            test_accuracy=t_accuracy,
            rollout_lr=sorted(ind_rollout_lrs)[n_pop // 2],
            finetune_lr=sorted(ind_finetune_lrs)[n_pop // 2],
            recovery_rate=rec_rate,
            avg_n_communities=avg_n_comm,
            avg_community_size=avg_comm_size,
            avg_crossover_loss=avg_cross_loss,
            avg_crossover_weight_delta=avg_xw_delta,
            avg_crossover_per_weight_delta=avg_xw_per,
            avg_modularity=avg_q,
            avg_donor_similarity=avg_donor_sim,
            boost_cos=b_cos,
            ens_val_fitness=ens_val_f,
            ens_val_accuracy=ens_val_a,
            ens_train_fitness=ens_tr_f,
            ens_train_accuracy=ens_tr_a,
            ens_test_fitness=ens_t_f,
            ens_test_accuracy=ens_t_a,
        )
        history.append(stats)

        parts = [
            f"gen={stats.generation}",
            f"evals={stats.evals_used}",
            f"train={tr_fitness:.6f}/{tr_accuracy:.4f}",
            f"val={val_loss:.6f}/{best_acc:.4f}",
        ]
        if test_data is not None:
            parts.append(f"test={t_fitness:.6f}/{t_accuracy:.4f}")
        if ens_val_f is not None:
            parts.append(f"ens_train={ens_tr_f:.6f}/{ens_tr_a:.4f}")
            parts.append(f"ens_val={ens_val_f:.6f}/{ens_val_a:.4f}")
            if ens_t_f is not None:
                parts.append(f"ens_test={ens_t_f:.6f}/{ens_t_a:.4f}")
        parts += [
            f"avg_loss={stats.avg_fitness:.6f}",
            f"rollout={stats.avg_rollout_fitness:.6f}",
            f"cos={stats.cosine_similarity:.4f}",
            f"donor_sim={stats.avg_donor_similarity:.4f}",
            f"ro_lr={stats.rollout_lr:.5f}",
            f"ft_lr={stats.finetune_lr:.5f}",
            f"rec={stats.recovery_rate:.2f}",
            f"comm={stats.avg_n_communities:.1f}x{stats.avg_community_size:.0f}",
            f"Q={stats.avg_modularity:.4f}",
            f"xloss={stats.avg_crossover_loss:.6f}",
            f"xΔw={stats.avg_crossover_weight_delta:.4f}",
            f"xΔw/w={stats.avg_crossover_per_weight_delta:.6f}",
            f"bcos={stats.boost_cos:.4f}",
        ]
        logger.info("  ".join(parts))

        rollout_fitnesses = []
        gen_n_improved = 0
        gen_n_fos_tried = 0
        gen_fos_counts = []
        gen_fos_sizes = []
        gen_crossover_losses = []
        gen_crossover_weight_deltas = []
        gen_crossover_per_weight_deltas = []
        gen_modularities = []
        gen_donor_similarities = []

    # Log initial population state (generation 0)
    _log_generation()

    # --- Main loop (Algorithm 3.5) ---
    while pop.evals_used < config.max_evaluations:
        generation += 1

        # Collect activation signs for neuron similarity alignment
        # (one forward pass per individual — signs only to save RAM)
        activations_cache: dict[int, dict[int, torch.Tensor]] | None = None
        if config.alignment == "neuron_similarity":
            activations_cache = {}
            for idx in range(len(pop)):
                activations_cache[idx] = pop[idx].get_activation_signs(data)

        for i in range(len(pop)):
            if pop.evals_used >= config.max_evaluations:
                break

            p_i = pop[i]

            # 1. Select donor via rank-proportional selection (never self)
            donor_idx = rank_proportional_selection(pop, exclude=i)
            p_donor = pop[donor_idx]

            # 2. Normalize donor layer magnitudes to match parent (copy)
            p_donor = layer_normalize(p_i, p_donor)

            # 2b. Optionally apply neuron alignment
            if config.alignment == "neuron_similarity":
                p_donor = activation_similarity_rearrange(
                    p_i, p_donor,
                    activations_cache[i], activations_cache[donor_idx],
                )
            elif config.alignment == "rebasin":
                p_donor = rebasin_rearrange(p_i, p_donor)

            # 2c. Measure parent–donor cosine similarity (post-normalize, post-alignment)
            _w_i = p_i.get_weights()
            _w_d = p_donor.get_weights()
            _sim = (_w_i @ _w_d / (_w_i.norm().clamp(min=1e-8) * _w_d.norm().clamp(min=1e-8))).item()
            gen_donor_similarities.append(_sim)

            # 3. Build neuron-level proximity graph
            graph, w_avg = build_neuron_graph(p_i, p_donor)

            # 4. Leiden community detection → FOS
            fos, q = build_fos_from_neuron_graph(
                graph, p_i.layer_sizes,
                leiden_resolution=config.leiden_resolution,
                max_communities=config.max_communities,
                w_avg=w_avg,
            )
            gen_modularities.append(q)

            # 5. Sample boosted training data for this individual
            if sample_weights is not None:
                idx_boost = torch.multinomial(
                    sample_weights[i], n_train, replacement=True,
                )
                train_data_i = data[idx_boost]
                train_labels_i = data_labels[idx_boost]
            else:
                train_data_i = data
                train_labels_i = data_labels

            # 6. ROEM (Algorithm 3.6) — per-individual adaptive LRs
            result = roem(
                p_i, p_donor, fos, train_data_i, train_labels_i, config.roem,
                val_data=eval_data, val_labels=eval_labels,
                rollout_lr=ind_rollout_lrs[i],
                finetune_lr=ind_finetune_lrs[i],
                p0_opt_state=ind_opt_states[i],
            )
            offspring = result.offspring
            ind_rollout_lrs[i] = result.rollout_lr
            ind_finetune_lrs[i] = result.finetune_lr
            ind_opt_states[i] = result.opt_state
            pop.add_evals(result.evals_used)
            rollout_fitnesses.append(result.rollout_fitness)
            gen_n_improved += result.n_improved
            gen_n_fos_tried += result.n_fos_tried
            gen_fos_counts.append(len(fos))
            gen_fos_sizes.extend(len(f) for f in fos)
            gen_crossover_losses.append(result.avg_crossover_loss)
            gen_crossover_weight_deltas.append(result.avg_crossover_weight_delta)
            gen_crossover_per_weight_deltas.append(result.avg_crossover_per_weight_delta)

            # 7. Replace parent if offspring is better
            #    (ROEM already handles acceptance; if rejected, offspring IS p_i)
            if offspring is not p_i:
                pop[i] = offspring
                pop.set_fitness(i, offspring.fitness(eval_data, eval_labels, config.roem.fitness_metric))
                pop.add_evals(1)  # one full dataset evaluation
            # If offspring is p_i, fitness is already set from ROEM's parent eval

            # 8. Update boosting weights: boost misclassified samples
            if sample_weights is not None:
                current = pop[i]
                chunk = current.eval_batch_size
                with torch.no_grad():
                    wrong = torch.zeros(n_train, dtype=torch.bool, device=data.device)
                    for _s in range(0, n_train, chunk):
                        _e = min(_s + chunk, n_train)
                        _p = current(data[_s:_e])
                        if current.loss_type == "ce":
                            wrong[_s:_e] = _p.argmax(dim=1) != labels[_s:_e].argmax(dim=1)
                        else:
                            wrong[_s:_e] = ((_p >= 0.5).float() != labels[_s:_e]).any(dim=1)
                    sample_weights[i][wrong] *= config.boosting_factor
                    # Renormalize so weights sum to n_train
                    sample_weights[i] *= n_train / sample_weights[i].sum()

            # Free intermediates from this individual's iteration
            del graph, w_avg, fos
            if p_donor is not pop[donor_idx]:
                del p_donor  # aligned copy

        # Log after each generation
        _log_generation()

        # Update config with median LR for logging
        _median_lr = sorted(ind_rollout_lrs)[n_pop // 2]
        if config.roem.use_adamw:
            config.roem.adamw_rollout_lr = _median_lr
        else:
            config.roem.rollout_lr = _median_lr

        # Adaptive Leiden resolution: steer recovery rate toward target
        if config.target_recovery_rate is not None:
            rec = history[-1].recovery_rate
            target = config.target_recovery_rate
            if config.leiden_resolution is None:
                config.leiden_resolution = 0.95  # start from standard modularity
            if rec < target:
                config.leiden_resolution *= 1.0  # too destructive → more communities
            elif rec > target:
                config.leiden_resolution /= 1.0  # too easy → fewer communities

        # Free accumulated garbage between generations
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Callback for external monitoring
        if callback is not None:
            stats = history[-1]  # use the stats we just logged
            if callback(pop, stats):
                logger.info("Early stop requested by callback at evals=%d", pop.evals_used)
                break

    logger.info(
        "MAGD finished: %d evals, %d generations, best acc=%.4f",
        pop.evals_used, generation, pop.best_individual.accuracy(eval_data, eval_labels),
    )
    return pop.best_individual, history
