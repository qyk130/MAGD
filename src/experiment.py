"""Experiment runner for thesis §3.6 gradient-assisted experiments.

Runs all baseline configurations on n-bit parity and MNIST problems:
  MOD, MOD_NS, Uniform, Uniform_NS, No, gSBX, gSBX_NS, SGD, Adam

Each configuration is run 20 times; reports best-in-population MSE
averaged over runs.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

import torch

from src.config import MAGDConfig
from src.crossover import cross_with_mask, gsbx_crossover
from src.magd import run_magd, GenerationStats
from src.warmup import warmup_population
from src.network import FeedForwardNet
from src.problem import resolve_problem
from src.roem import ROEMConfig, ROEMResult, roem

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Device helper
# ------------------------------------------------------------------

def _resolve_device(device: str) -> torch.device:
    """Resolve device string to torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _log_run_summary(
    cfg: "ExperimentConfig",
    run_id: int,
    result: "RunResult",
    train_mse: float,
    train_acc: float,
) -> None:
    """Log a one-line summary at the end of a single run.

    Format: Run N/M [config]:  train=loss/acc  val=loss/acc  test=loss/acc  (Xs)
    """
    parts = [
        f"Run {run_id + 1}/{cfg.n_runs} [{cfg.name}]:",
        f"train={train_mse:.6f}/{train_acc:.4f}",
        f"val={result.best_fitness:.4f}",
    ]
    if result.test_mse is not None:
        parts.append(f"test={result.test_mse:.6f}/{result.test_accuracy:.4f}")
    parts.append(f"({result.wall_time:.1f}s)")
    logger.info("  ".join(parts))


# ------------------------------------------------------------------
# Experiment configuration
# ------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Configuration for a full experiment."""

    name: str = "MOD_NS"
    problem: str = "parity"  # "parity", "mnist", or "mnist_parity"
    n_bits: int = 8    # only used when problem == "parity"
    k_digits: int = 2  # only used when problem == "mnist_parity"
    n_runs: int = 20
    max_evaluations: int = 1_000_000
    population_size: int = 10
    seed_base: int = 42  # run i uses seed_base + i
    output_dir: str = "results"
    device: str = "auto"  # "auto", "cpu", "cuda"

    # Network architecture override (None = auto from problem)
    layer_sizes: list[int] | None = None

    # ROEM defaults (thesis §3.6.3)
    rollout_epochs: int = 5
    rollout_lr: float = 0.1
    finetune_epochs: int = 100
    finetune_lr: float = 0.001
    batch_size: int = 64

    # Leiden resolution for RBConfigurationVertexPartition (None = standard modularity)
    leiden_resolution: float | None = None
    # Max FOS communities (None = all from modularity)
    max_communities: int | None = None
    # Target recovery rate for adaptive Leiden resolution (None = no adaptation)
    target_recovery_rate: float | None = None
    # Adaptive rollout/finetune LR
    adaptive_rollout_lr: bool = False
    adaptive_finetune_lr: bool = False
    # L2 regularization
    weight_decay: float = 0.0
    # Population warmup: train each individual with Adam before EA loop
    warmup_epochs: int = 0
    # Prune after warmup using EMP (inverse Simpson index per layer)
    warmup_prune: bool = True
    # Boosting: reweight training samples by misclassification
    boosting: bool = False
    boosting_factor: float = 3.0
    # Neuron group dropout: 0 = disabled, >1 = number of fixed groups per layer
    neuron_dropout_groups: int = 0
    # Number of groups to freeze per epoch (must be < neuron_dropout_groups)
    neuron_dropout_n_drop: int = 1
    # Standard dropout rate for single-model baselines (0.0 = disabled)
    dropout_rate: float = 0.0
    # Hidden-layer activation function
    activation: str = "relu"
    # Label smoothing for CE loss: y = y*(1-ε) + ε/K.  0 = disabled.
    label_smoothing: float = 0.1

    # EA fitness metric: "neg_loss" (negative loss, higher=better) or "accuracy"
    fitness_metric: str = "neg_loss"

    # AdamW rollout/finetune (alternative to SGD inside ROEM)
    use_adamw: bool = False
    transfer_second_moment: bool = True   # warm-start exp_avg_sq from parent
    transfer_first_moment: bool = False   # also warm-start exp_avg from parent
    adamw_rollout_lr: float = 1e-3
    adamw_finetune_lr: float = 1e-4

    # Pre-loaded data (CPU tensors) to avoid redundant loads across workers.
    # Not serialised — inherited via fork or passed directly.
    # 2-tuple (data, labels) for parity; 6-tuple (train, labels, val,
    # val_labels, test, test_labels) for MNIST.
    preloaded_data: tuple[torch.Tensor, ...] | None = field(
        default=None, repr=False,
    )


@dataclass
class RunResult:
    """Result from a single run."""

    run_id: int
    seed: int
    best_fitness: float      # validation accuracy of the best model found
    evals_used: int
    wall_time: float
    history: list[dict] = field(default_factory=list)
    val_accuracy: float | None = None   # validation accuracy of the best model (same as best_fitness)
    test_mse: float | None = None
    test_accuracy: float | None = None


@dataclass
class ExperimentResult:
    """Aggregated results from all runs of one configuration."""

    name: str
    n_bits: int = 0
    problem: str = "parity"
    k_digits: int = 2
    n_runs: int = 0
    runs: list[RunResult] = field(default_factory=list)

    @property
    def avg_best_fitness(self) -> float:
        return sum(r.best_fitness for r in self.runs) / len(self.runs)

    @property
    def best_fitness_values(self) -> list[float]:
        return [r.best_fitness for r in self.runs]

    def summary(self) -> str:
        accs = self.best_fitness_values
        avg = self.avg_best_fitness
        best = max(accs)
        worst = min(accs)
        problem_str = resolve_problem(self.problem, self.n_bits, self.k_digits).display_name
        return (
            f"{self.name} ({problem_str}): "
            f"avg_acc={avg:.4f}, best={best:.4f}, worst={worst:.4f} "
            f"({self.n_runs} runs)"
        )


# ------------------------------------------------------------------
# Problem helpers
# ------------------------------------------------------------------

def _arch(cfg: ExperimentConfig) -> list[int]:
    """Get network architecture from config."""
    if cfg.layer_sizes is not None:
        return list(cfg.layer_sizes)
    return resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).layer_sizes


def _problem_tag(cfg: ExperimentConfig) -> str:
    """File-naming tag for this problem."""
    return resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).tag


def _load_data(
    cfg: ExperimentConfig,
    device: torch.device,
    preloaded: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor | None, torch.Tensor | None]:
    """Load data for the configured problem, moved to *device*.

    Returns (train_data, train_labels, val_data, val_labels,
             test_data, test_labels).
    For MNIST, the 60K training set is split into 50K train + 10K val,
    and the 10K test set is returned separately.
    For parity, val = train and test = None.

    If *preloaded* is provided (CPU tensors), use it instead of loading
    from disk.  A 6-tuple is unpacked as (train, labels, val, val_labels,
    test, test_labels); a 4-tuple as (train, labels, val, val_labels);
    a 2-tuple reuses train data as val data.
    """
    test_data = None
    test_labels = None
    if preloaded is not None:
        if len(preloaded) == 6:
            train_data, train_labels, val_data, val_labels, test_data, test_labels = preloaded
        elif len(preloaded) == 4:
            train_data, train_labels, val_data, val_labels = preloaded
        else:
            train_data, train_labels = preloaded[0], preloaded[1]
            val_data, val_labels = train_data, train_labels
    else:
        spec = resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits)
        (train_data, train_labels), (val_data, val_labels), (test_data, test_labels) = spec.load_data()
    return (
        train_data.to(device), train_labels.to(device),
        val_data.to(device), val_labels.to(device),
        test_data.to(device) if test_data is not None else None,
        test_labels.to(device) if test_labels is not None else None,
    )


# ------------------------------------------------------------------
# Run functions for each configuration
# ------------------------------------------------------------------

def run_mod_ns(cfg: ExperimentConfig) -> ExperimentResult:
    """MOD_NS: ROEM + Modularity-based linkage + Neuron Similarity."""
    return _run_magd_variant(cfg, alignment="neuron_similarity")


def run_mod(cfg: ExperimentConfig) -> ExperimentResult:
    """MOD: ROEM + Modularity-based linkage, no alignment."""
    return _run_magd_variant(cfg, alignment="none")


def run_mod_rb(cfg: ExperimentConfig) -> ExperimentResult:
    """MOD_RB: ROEM + Modularity-based linkage + Git Re-Basin."""
    return _run_magd_variant(cfg, alignment="rebasin")


def _run_magd_variant(cfg: ExperimentConfig, alignment: str) -> ExperimentResult:
    """Run the full MAGD algorithm (Algorithm 3.5) for all runs."""
    device = _resolve_device(cfg.device)
    train_data, train_labels, val_data, val_labels, test_data, test_labels = _load_data(
        cfg, device, preloaded=cfg.preloaded_data,
    )
    result = ExperimentResult(
        name=cfg.name, n_bits=cfg.n_bits, problem=cfg.problem, k_digits=cfg.k_digits, n_runs=cfg.n_runs,
    )

    for run_id in range(cfg.n_runs):
        seed = cfg.seed_base + run_id * 100
        magd_cfg = MAGDConfig(
            layer_sizes=_arch(cfg),
            init=resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).init,
            loss=resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).loss,
            activation=cfg.activation,
            population_size=cfg.population_size,
            max_evaluations=cfg.max_evaluations,
            roem=ROEMConfig(
                rollout_epochs=cfg.rollout_epochs,
                rollout_lr=cfg.rollout_lr,
                finetune_epochs=cfg.finetune_epochs,
                finetune_lr=cfg.finetune_lr,
                batch_size=cfg.batch_size,
                weight_decay=cfg.weight_decay,
                adaptive_lr=cfg.adaptive_rollout_lr,
                adaptive_finetune_lr=cfg.adaptive_finetune_lr,
                fitness_metric=cfg.fitness_metric,
                use_adamw=cfg.use_adamw,
                transfer_second_moment=cfg.transfer_second_moment,
                transfer_first_moment=cfg.transfer_first_moment,
                adamw_rollout_lr=cfg.adamw_rollout_lr,
                adamw_finetune_lr=cfg.adamw_finetune_lr,
            ),
            alignment=alignment,
            leiden_resolution=cfg.leiden_resolution,
            max_communities=cfg.max_communities,
            target_recovery_rate=cfg.target_recovery_rate,
            adaptive_rollout_lr=cfg.adaptive_rollout_lr,
            adaptive_finetune_lr=cfg.adaptive_finetune_lr,
            warmup_epochs=cfg.warmup_epochs,
            warmup_prune=cfg.warmup_prune,
            boosting=cfg.boosting,
            boosting_factor=cfg.boosting_factor,
            neuron_dropout_groups=cfg.neuron_dropout_groups,
            neuron_dropout_n_drop=cfg.neuron_dropout_n_drop,
            label_smoothing=cfg.label_smoothing,
            seed=seed,
        )
        t0 = time.time()
        best_net, history = run_magd(
            train_data, train_labels, magd_cfg,
            val_data=val_data, val_labels=val_labels,
            test_data=test_data, test_labels=test_labels,
        )
        wall = time.time() - t0

        v_acc = best_net.accuracy(val_data, val_labels)
        tr_mse = best_net.evaluate(train_data, train_labels)
        tr_acc = best_net.accuracy(train_data, train_labels)
        t_mse = best_net.evaluate(test_data, test_labels) if test_data is not None else None
        t_acc = best_net.accuracy(test_data, test_labels) if test_data is not None else None
        run_result = RunResult(
            run_id=run_id,
            seed=seed,
            best_fitness=v_acc,
            evals_used=history[-1].evals_used if history else 0,
            wall_time=wall,
            history=[asdict(s) for s in history],
            val_accuracy=v_acc,
            test_mse=t_mse,
            test_accuracy=t_acc,
        )
        result.runs.append(run_result)
        _log_run_summary(cfg, run_id, run_result, tr_mse, tr_acc)

        # Free run artifacts before next run
        del best_net, history
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info(result.summary())
    return result


def run_uniform(cfg: ExperimentConfig, alignment: str = "none") -> ExperimentResult:
    """Uniform: ROEM + uniform crossover, 10 random masks per ROEM call.

    Instead of FOS from Leiden, generates 10 random uniform-crossover masks.
    The best rollout result is fine-tuned (same ROEM schedule).
    """
    return _run_baseline_crossover(cfg, crossover_type="uniform", alignment=alignment)


def run_gsbx(cfg: ExperimentConfig, alignment: str = "none") -> ExperimentResult:
    """gSBX: ROEM + gradient-based SBX crossover.

    Generates 10 offspring via gSBX, picks best after rollout, fine-tunes.
    """
    return _run_baseline_crossover(cfg, crossover_type="gsbx", alignment=alignment)


def run_no_crossover_sgd(cfg: ExperimentConfig) -> ExperimentResult:
    """No_SGD: population EA with no crossover, SGD rollout + finetune.

    Each individual is improved independently (no donor selected, no weight
    mixing).  Maintains population structure and evaluation budget accounting
    identical to the crossover variants — the only difference is the absence
    of the crossover step.  Thesis baseline "No".
    """
    return _run_baseline_crossover(cfg, crossover_type="none", alignment="none",
                                   optimizer_type="sgd")


def run_no_crossover_adam(cfg: ExperimentConfig) -> ExperimentResult:
    """No_Adam: population EA with no crossover, AdamW rollout + finetune.

    Same as No_SGD but uses AdamW instead of SGD for the rollout and
    finetune phases.  Isolates the effect of the optimizer choice from the
    effect of crossover.  Not in the original thesis.
    """
    return _run_baseline_crossover(cfg, crossover_type="none", alignment="none",
                                   optimizer_type="adam")


def _run_baseline_crossover(
    cfg: ExperimentConfig,
    crossover_type: str,
    alignment: str,
    optimizer_type: str = "sgd",
) -> ExperimentResult:
    """Run a baseline crossover variant using custom FOS/crossover in ROEM."""
    from src.population import (
        Population,
        create_population,
        rank_proportional_selection,
    )
    from src.neuron_similarity import activation_similarity_rearrange, rebasin_rearrange
    import random

    device = _resolve_device(cfg.device)
    train_data, train_labels, val_data, val_labels, test_data, test_labels = _load_data(
        cfg, device, preloaded=cfg.preloaded_data,
    )
    arch = _arch(cfg)
    roem_cfg = ROEMConfig(
        rollout_epochs=cfg.rollout_epochs,
        rollout_lr=cfg.rollout_lr,
        finetune_epochs=cfg.finetune_epochs,
        finetune_lr=cfg.finetune_lr,
        batch_size=cfg.batch_size,
        weight_decay=cfg.weight_decay,
        adaptive_lr=cfg.adaptive_rollout_lr,
        adaptive_finetune_lr=cfg.adaptive_finetune_lr,
        fitness_metric=cfg.fitness_metric,
        use_adamw=cfg.use_adamw,
        transfer_second_moment=cfg.transfer_second_moment,
        transfer_first_moment=cfg.transfer_first_moment,
        adamw_rollout_lr=cfg.adamw_rollout_lr,
        adamw_finetune_lr=cfg.adamw_finetune_lr,
    )

    # Label smoothing on training labels only
    loss_type = resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).loss
    eps = cfg.label_smoothing
    if eps > 0 and loss_type == "ce":
        K = train_labels.shape[1]
        smooth_labels = train_labels * (1 - eps - eps / (K - 1)) + eps / (K - 1)
    elif eps > 0 and loss_type == "bce":
        # Blend hard targets toward 0.5 to prevent logit explosion
        smooth_labels = train_labels * (1 - eps) + eps * 0.5
    else:
        smooth_labels = train_labels

    result = ExperimentResult(
        name=cfg.name, n_bits=cfg.n_bits, problem=cfg.problem, k_digits=cfg.k_digits, n_runs=cfg.n_runs,
    )

    for run_id in range(cfg.n_runs):
        seed = cfg.seed_base + run_id * 100
        torch.manual_seed(seed)
        random.seed(seed)

        init = resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).init
        loss = loss_type
        pop = create_population(cfg.population_size, arch, device=device, init=init, loss=loss, batch_size=cfg.batch_size, activation=cfg.activation)

        history: list[dict] = []

        # Warmup: shared helper (matches run_magd semantics)
        warmup_entries = warmup_population(
            pop,
            cfg.warmup_epochs,
            train_data, smooth_labels,
            val_data, val_labels,
            batch_size=cfg.batch_size,
            weight_decay=cfg.weight_decay,
            fitness_metric=roem_cfg.fitness_metric,
            warmup_prune=cfg.warmup_prune,
            test_data=test_data,
            test_labels=test_labels,
        )
        # Warmup history entries mirror run_magd: we use the same
        # GenerationStats dataclass (then asdict) so the baseline and
        # MAGD share identical schemas.  Fields that aren't meaningful
        # during warmup (rollout, crossover, FOS, modularity, donor
        # similarity, boost) remain at their dataclass defaults.
        for entry in warmup_entries:
            history.append(asdict(GenerationStats(
                evals_used=entry["evals_used"],
                generation=0,
                val_fitness=entry["val_fitness"],
                avg_fitness=entry["val_fitness"],
                cosine_similarity=0.0,
                val_accuracy=entry["val_accuracy"],
                test_fitness=entry["test_fitness"],
                test_accuracy=entry["test_accuracy"],
            )))

        pop.evaluate_all(val_data, val_labels)

        # Per-individual adaptive LRs (mirrors run_magd)
        _init_ro_lr = roem_cfg.adamw_rollout_lr if roem_cfg.use_adamw else roem_cfg.rollout_lr
        _init_ft_lr = roem_cfg.adamw_finetune_lr if roem_cfg.use_adamw else roem_cfg.finetune_lr
        ind_rollout_lrs = [_init_ro_lr] * cfg.population_size
        ind_finetune_lrs = [_init_ft_lr] * cfg.population_size
        ind_opt_states: list[dict | None] = [None] * cfg.population_size

        generation = 0

        # Per-generation accumulators (same as run_magd)
        rollout_fitnesses: list[float] = []
        gen_n_improved = 0
        gen_n_fos_tried = 0
        gen_fos_counts: list[int] = []
        gen_fos_sizes: list[int] = []
        gen_crossover_losses: list[float] = []
        gen_crossover_weight_deltas: list[float] = []
        gen_crossover_per_weight_deltas: list[float] = []

        def _log_generation() -> None:
            """Emit one history entry + log line for the current generation.

            Called once per outer loop iteration (mirroring run_magd), not
            per-individual or per-eval-interval.
            """
            best = pop.best_individual
            tr_mse = best.evaluate(train_data, train_labels)
            tr_acc = best.accuracy(train_data, train_labels)
            v_loss = best.evaluate(val_data, val_labels)
            v_acc = best.accuracy(val_data, val_labels)
            t_mse = best.evaluate(test_data, test_labels) if test_data is not None else None
            t_acc = best.accuracy(test_data, test_labels) if test_data is not None else None
            cos_sim = pop.pairwise_cosine_similarity()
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
            history.append({
                "evals_used": pop.evals_used,
                "val_fitness": v_loss,
                "val_accuracy": v_acc,
                "avg_fitness": pop.avg_fitness,
                "cosine_similarity": cos_sim,
                "train_fitness": tr_mse,
                "train_accuracy": tr_acc,
                "test_fitness": t_mse,
                "test_accuracy": t_acc,
                "avg_rollout_fitness": avg_rollout,
                "recovery_rate": rec_rate,
                "avg_n_communities": avg_n_comm,
                "avg_community_size": avg_comm_size,
                "avg_crossover_loss": avg_cross_loss,
                "avg_crossover_weight_delta": avg_xw_delta,
                "avg_crossover_per_weight_delta": avg_xw_per,
            })
            parts = [
                f"gen={generation}",
                f"evals={pop.evals_used}",
                f"train={tr_mse:.6f}/{tr_acc:.4f}",
                f"val={v_loss:.6f}/{v_acc:.4f}",
            ]
            if t_mse is not None:
                parts.append(f"test={t_mse:.6f}/{t_acc:.4f}")
            parts += [
                f"avg_loss={pop.avg_fitness:.6f}",
                f"rollout={avg_rollout:.6f}",
                f"cos={cos_sim:.4f}",
                f"ro_lr={sorted(ind_rollout_lrs)[cfg.population_size // 2]:.5f}",
                f"ft_lr={sorted(ind_finetune_lrs)[cfg.population_size // 2]:.5f}",
                f"rec={rec_rate:.2f}",
                f"comm={avg_n_comm:.1f}x{avg_comm_size:.0f}",
                f"xloss={avg_cross_loss:.6f}",
                f"xΔw={avg_xw_delta:.4f}",
                f"xΔw/w={avg_xw_per:.6f}",
            ]
            logger.info("  ".join(parts))

        # Initial (post-warmup, pre-evolution) state — matches run_magd's
        # generation-0 entry.
        _log_generation()
        t0 = time.time()

        while pop.evals_used < cfg.max_evaluations:
            generation += 1

            # Reset per-generation accumulators
            rollout_fitnesses = []
            gen_n_improved = 0
            gen_n_fos_tried = 0
            gen_fos_counts = []
            gen_fos_sizes = []
            gen_crossover_losses = []
            gen_crossover_weight_deltas = []
            gen_crossover_per_weight_deltas = []

            # Collect activations for neuron similarity alignment
            act_cache = None
            if alignment == "neuron_similarity":
                act_cache = {
                    idx: pop[idx].get_activation_signs(train_data)
                    for idx in range(len(pop))
                }

            for i in range(len(pop)):
                if pop.evals_used >= cfg.max_evaluations:
                    break

                p_i = pop[i]
                donor_idx = rank_proportional_selection(pop, exclude=i)
                p_donor = pop[donor_idx]

                if alignment == "neuron_similarity":
                    p_donor = activation_similarity_rearrange(
                        p_i, p_donor, act_cache[i], act_cache[donor_idx],
                    )
                elif alignment == "rebasin":
                    p_donor = rebasin_rearrange(p_i, p_donor)

                n_weights = p_i.num_weights

                crossover_fn = None
                if crossover_type == "uniform":
                    fos = []
                    for _ in range(10):
                        mask = [j for j in range(n_weights) if random.random() < 0.5]
                        if mask:
                            fos.append(mask)
                    if not fos:
                        fos = [list(range(n_weights))]
                elif crossover_type == "gsbx":
                    fos = [[]] * 10
                    _d, _l = train_data, smooth_labels
                    crossover_fn = lambda p0, p1, fi, _d=_d, _l=_l: gsbx_crossover(p0, p1, _d, _l, eta=20.0)
                elif crossover_type == "none":
                    fos = [[]]
                else:
                    raise ValueError(f"Unknown crossover_type: {crossover_type}")

                roem_result = roem(
                    p_i, p_donor, fos, train_data, smooth_labels, roem_cfg,
                    val_data=val_data, val_labels=val_labels,
                    rollout_lr=ind_rollout_lrs[i],
                    finetune_lr=ind_finetune_lrs[i],
                    p0_opt_state=ind_opt_states[i],
                    crossover_fn=crossover_fn,
                )

                ind_rollout_lrs[i] = roem_result.rollout_lr
                ind_finetune_lrs[i] = roem_result.finetune_lr
                ind_opt_states[i] = roem_result.opt_state
                offspring = roem_result.offspring
                pop.add_evals(roem_result.evals_used)
                rollout_fitnesses.append(roem_result.rollout_fitness)
                gen_n_improved += roem_result.n_improved
                gen_n_fos_tried += roem_result.n_fos_tried
                gen_fos_counts.append(roem_result.n_fos_tried)
                gen_fos_sizes.extend(len(f) for f in fos)
                gen_crossover_losses.append(roem_result.avg_crossover_loss)
                gen_crossover_weight_deltas.append(roem_result.avg_crossover_weight_delta)
                gen_crossover_per_weight_deltas.append(roem_result.avg_crossover_per_weight_delta)

                if offspring is not p_i:
                    pop[i] = offspring
                    pop.set_fitness(i, offspring.fitness(val_data, val_labels, roem_cfg.fitness_metric))
                    pop.add_evals(1)  # one full dataset evaluation

            # Log once per generation (after the full population has been
            # processed), matching run_magd's cadence.
            _log_generation()

        wall = time.time() - t0
        best = pop.best_individual
        tr_mse = best.evaluate(train_data, train_labels)
        tr_acc = best.accuracy(train_data, train_labels)
        v_acc = best.accuracy(val_data, val_labels)
        t_mse = best.evaluate(test_data, test_labels) if test_data is not None else None
        t_acc = best.accuracy(test_data, test_labels) if test_data is not None else None
        run_result = RunResult(
            run_id=run_id,
            seed=seed,
            best_fitness=v_acc,
            evals_used=pop.evals_used,
            wall_time=wall,
            history=history,
            val_accuracy=v_acc,
            test_mse=t_mse,
            test_accuracy=t_acc,
        )
        result.runs.append(run_result)
        _log_run_summary(cfg, run_id, run_result, tr_mse, tr_acc)

        # Free run artifacts before next run
        del pop, history
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info(result.summary())
    return result


def _train_epochs(
    net: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float,
    optimizer_type: str = "sgd",
) -> int:
    """Train a network for a fixed number of epochs. Returns evals consumed."""
    if optimizer_type == "sgd":
        return net.train_sgd(data, labels, epochs=epochs, lr=lr,
                             batch_size=batch_size, weight_decay=weight_decay)
    # Adam path
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = net.get_loss_fn()
    n = data.size(0)
    device = data.device
    use_amp = device.type == "cuda"
    for _ in range(epochs):
        net.advance_dropout()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                preds = net(data[idx])
                loss = loss_fn(preds, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
    net.eval()
    return epochs



# ------------------------------------------------------------------
# Pure SGD / Adam baselines (non-population)
# ------------------------------------------------------------------

def run_sgd_baseline(cfg: ExperimentConfig) -> ExperimentResult:
    """SGD baseline: single model, LR=0.01, trained for budget epochs."""
    return _run_single_model_baseline(cfg, optimizer_type="sgd")


def run_adam_baseline(cfg: ExperimentConfig) -> ExperimentResult:
    """Adam baseline: single model, LR=0.001, trained for budget epochs."""
    return _run_single_model_baseline(cfg, optimizer_type="adam")


def _run_single_model_baseline(
    cfg: ExperimentConfig,
    optimizer_type: str,
) -> ExperimentResult:
    """Run a single-model (non-population) training baseline."""
    import random

    device = _resolve_device(cfg.device)
    train_data, train_labels, val_data, val_labels, test_data, test_labels = _load_data(
        cfg, device, preloaded=cfg.preloaded_data,
    )
    arch = _arch(cfg)
    logger.info("[%s] device=%s  data=%s  arch=%s", cfg.name, device, train_data.device, arch)

    # Label smoothing on training labels only
    loss_type = resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).loss
    eps = cfg.label_smoothing
    if eps > 0 and loss_type == "ce":
        K = train_labels.shape[1]
        smooth_labels = train_labels * (1 - eps - eps / (K - 1)) + eps / (K - 1)
    elif eps > 0 and loss_type == "bce":
        # Blend hard targets toward 0.5 to prevent logit explosion
        smooth_labels = train_labels * (1 - eps) + eps * 0.5
    else:
        smooth_labels = train_labels

    result = ExperimentResult(
        name=cfg.name, n_bits=cfg.n_bits, problem=cfg.problem, k_digits=cfg.k_digits, n_runs=cfg.n_runs,
    )

    for run_id in range(cfg.n_runs):
        seed = cfg.seed_base + run_id * 100
        torch.manual_seed(seed)
        random.seed(seed)

        init = resolve_problem(cfg.problem, cfg.n_bits, cfg.k_digits).init
        loss = loss_type
        net = FeedForwardNet(arch, init=init, loss=loss, dropout=cfg.dropout_rate, activation=cfg.activation)
        net = net.to(device)
        net.train()

        if optimizer_type == "sgd":
            optimizer = torch.optim.SGD(net.parameters(), lr=0.01,
                                        weight_decay=cfg.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.max_evaluations, eta_min=1e-5,
            )
        elif optimizer_type == "adam":
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.max_evaluations, eta_min=1e-6,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

        loss_fn = net.get_loss_fn()
        n = train_data.size(0)
        use_amp = device.type == "cuda"

        history: list[dict] = []
        next_log_at = 0
        total_evals = 0
        # Best-checkpoint tracking: single-model trainers can regress (e.g.
        # Adam overfitting or collapsing), so we record the best val MSE seen
        # and the corresponding val accuracy.
        best_val_acc = 0.0
        t0 = time.time()

        epoch = 0
        while total_evals < cfg.max_evaluations:
            perm = torch.randperm(n, device=device)
            for start in range(0, n, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    preds = net(train_data[idx])
                    loss = loss_fn(preds, smooth_labels[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                optimizer.step()
            total_evals += 1  # one full dataset pass (epoch) completed
            epoch += 1
            scheduler.step()

            if total_evals >= next_log_at:
                net.eval()
                tr_loss = net.evaluate(train_data, train_labels)
                tr_acc = net.accuracy(train_data, train_labels)
                v_loss = net.evaluate(val_data, val_labels)
                v_acc = net.accuracy(val_data, val_labels)
                t_loss_ = net.evaluate(test_data, test_labels) if test_data is not None else None
                t_acc_ = net.accuracy(test_data, test_labels) if test_data is not None else None
                net.train()

                if v_acc > best_val_acc:
                    best_val_acc = v_acc

                history.append({
                    "evals_used": total_evals,
                    "val_fitness": v_loss,
                    "val_accuracy": v_acc,
                    "train_fitness": tr_loss,
                    "train_accuracy": tr_acc,
                    "test_fitness": t_loss_,
                    "test_accuracy": t_acc_,
                })
                current_lr = scheduler.get_last_lr()[0]
                log_parts = [
                    f"epoch={epoch}",
                    f"evals={total_evals}",
                    f"lr={current_lr:.2e}",
                    f"train={tr_loss:.6f}/{tr_acc:.4f}",
                    f"val={v_loss:.6f}/{v_acc:.4f}",
                ]
                if t_loss_ is not None:
                    log_parts.append(f"test={t_loss_:.6f}/{t_acc_:.4f}")
                logger.info("  ".join(log_parts))
                next_log_at = total_evals + 100

        wall = time.time() - t0
        net.eval()
        tr_mse = net.evaluate(train_data, train_labels)
        tr_acc = net.accuracy(train_data, train_labels)
        t_mse = net.evaluate(test_data, test_labels) if test_data is not None else None
        t_acc = net.accuracy(test_data, test_labels) if test_data is not None else None
        run_result = RunResult(
            run_id=run_id,
            seed=seed,
            best_fitness=best_val_acc,
            evals_used=total_evals,
            wall_time=wall,
            history=history,
            val_accuracy=best_val_acc,
            test_mse=t_mse,
            test_accuracy=t_acc,
        )
        result.runs.append(run_result)
        _log_run_summary(cfg, run_id, run_result, tr_mse, tr_acc)

        # Free run artifacts before next run
        del net, optimizer, scheduler, history
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info(result.summary())
    return result


# ------------------------------------------------------------------
# Per-problem method-hyperparameter defaults
# ------------------------------------------------------------------
# ProblemSpec holds problem-inherent data (architecture, loss, data loader,
# batch size).  Method hyperparameters (ROEM schedule, optimizer, Leiden,
# warmup, etc.) are ExperimentConfig fields; the tuning of those fields for
# each problem lives here, keyed by problem tag.  run_experiment() merges:
#     ExperimentConfig defaults  ←  PROBLEM_METHOD_DEFAULTS[tag]  ←  user kwargs

_PARITY_METHOD_DEFAULTS: dict = {
    "rollout_epochs": 5,
    "rollout_lr": 0.01,
    "finetune_epochs": 50,
    "finetune_lr": 0.001,
    "use_adamw": True,
    "adamw_rollout_lr": 2e-3,
    "adamw_finetune_lr": 1e-3,
    "transfer_second_moment": True,
    "transfer_first_moment": False,
    "adaptive_rollout_lr": True,
    "adaptive_finetune_lr": True,
    "fitness_metric": "neg_loss",
    "leiden_resolution": 1.2,
    "target_recovery_rate": None,
    "weight_decay": 0.01,
    "label_smoothing": 0.0,
    "warmup_epochs": 1000,
}

_MNIST_METHOD_DEFAULTS: dict = {
    "rollout_epochs": 1,
    "rollout_lr": 0.01,
    "finetune_epochs": 10,
    "finetune_lr": 0.001,
    "use_adamw": True,
    "adamw_rollout_lr": 2e-3,
    "adamw_finetune_lr": 1e-3,
    "transfer_second_moment": True,
    "transfer_first_moment": False,
    "adaptive_rollout_lr": True,
    "adaptive_finetune_lr": True,
    "fitness_metric": "neg_loss",
    "leiden_resolution": 1.1,
    "target_recovery_rate": 0.2,
    "weight_decay": 0.01,
    "label_smoothing": 0.1,
    "warmup_epochs": 500,
    "warmup_prune": False,
}

_HIFF_METHOD_DEFAULTS: dict = {
    "rollout_epochs": 1,
    "rollout_lr": 0.01,
    "finetune_epochs": 10,
    "finetune_lr": 0.001,
    "use_adamw": True,
    "adamw_rollout_lr": 2e-3,
    "adamw_finetune_lr": 1e-3,
    "transfer_second_moment": True,
    "transfer_first_moment": False,
    "adaptive_rollout_lr": True,
    "adaptive_finetune_lr": True,
    "fitness_metric": "neg_loss",
    "leiden_resolution": 1.1,
    "weight_decay": 0.01,
    "label_smoothing": 0.0,
    "warmup_epochs": 500,
}

_MNIST_PARITY_METHOD_DEFAULTS: dict = {
    "rollout_epochs": 1,
    "rollout_lr": 0.01,
    "finetune_epochs": 10,
    "finetune_lr": 0.001,
    "use_adamw": True,
    "adamw_rollout_lr": 2e-3,
    "adamw_finetune_lr": 1e-3,
    "transfer_second_moment": True,
    "transfer_first_moment": True,
    "adaptive_rollout_lr": True,
    "adaptive_finetune_lr": True,
    "fitness_metric": "neg_loss",
    "leiden_resolution": 1.13,
    "target_recovery_rate": 0.2,
    "weight_decay": 0.01,
    "label_smoothing": 0.1,
    "warmup_epochs": 500,
    "warmup_prune": False,
}

PROBLEM_METHOD_DEFAULTS: dict[str, dict] = {}
for _n in (8, 10, 12, 14, 16, 20, 22):
    PROBLEM_METHOD_DEFAULTS[f"{_n}bit"] = _PARITY_METHOD_DEFAULTS
PROBLEM_METHOD_DEFAULTS["mnist"] = _MNIST_METHOD_DEFAULTS
for _n in (8, 16, 32):
    PROBLEM_METHOD_DEFAULTS[f"hiff_{_n}"] = _HIFF_METHOD_DEFAULTS
for _k in (2, 3, 4):
    _tag = "mnist_parity" if _k == 2 else f"mnist_parity_{_k}"
    PROBLEM_METHOD_DEFAULTS[_tag] = _MNIST_PARITY_METHOD_DEFAULTS


# ------------------------------------------------------------------
# Configuration factory
# ------------------------------------------------------------------

@dataclass
class BaselineSpec:
    """Declarative description of one baseline variant.

    A baseline is fully specified by:
      * ``runner`` — the underlying loop (MAGD variant, crossover baseline,
        or single-model trainer).
      * ``runner_kwargs`` — structural arguments the runner accepts directly
        (e.g. ``alignment``, ``crossover_type``, ``optimizer_type``).
      * ``cfg_overrides`` — ExperimentConfig field overrides that define the
        variant (e.g. ``transfer_first_moment=False``).  Applied on top of
        PROBLEM_METHOD_DEFAULTS and under user ``method_overrides``.

    Adding a new variant = one dict entry.  No new function needed.
    """
    runner: Callable[..., ExperimentResult]
    runner_kwargs: dict = field(default_factory=dict)
    cfg_overrides: dict = field(default_factory=dict)


BASELINE_CONFIGS: dict[str, BaselineSpec] = {
    # --- Modularity-based crossover (main contribution) ---
    "MOD":    BaselineSpec(_run_magd_variant, {"alignment": "none"}),
    "MOD_NS": BaselineSpec(_run_magd_variant, {"alignment": "neuron_similarity"}),
    "MOD_RB": BaselineSpec(_run_magd_variant, {"alignment": "rebasin"}),

    # MOD_RB without parent→offspring AdamW-moment transfer.
    "MOD_RB_NT": BaselineSpec(
        _run_magd_variant,
        {"alignment": "rebasin"},
        cfg_overrides={"transfer_first_moment": False,
                       "transfer_second_moment": False},
    ),
    # MOD_RB transferring only First AdamW moments from parent.
    "MOD_RB_FT": BaselineSpec(
        _run_magd_variant,
        {"alignment": "rebasin"},
        cfg_overrides={"transfer_first_moment": True,
                       "transfer_second_moment": False},
    ),

    # MOD_RB transferring only Second AdamW moments from parent.
    "MOD_RB_ST": BaselineSpec(
        _run_magd_variant,
        {"alignment": "rebasin"},
        cfg_overrides={"transfer_first_moment": False,
                       "transfer_second_moment": True},
    ),


    # --- Uniform crossover baselines ---
    "Uniform":    BaselineSpec(_run_baseline_crossover, {"crossover_type": "uniform", "alignment": "none"}),
    "Uniform_NS": BaselineSpec(_run_baseline_crossover, {"crossover_type": "uniform", "alignment": "neuron_similarity"}),
    "Uniform_RB": BaselineSpec(_run_baseline_crossover, {"crossover_type": "uniform", "alignment": "rebasin"}),

    # --- Gradient-guided SBX crossover ---
    "gSBX":    BaselineSpec(_run_baseline_crossover, {"crossover_type": "gsbx", "alignment": "none"}),
    "gSBX_NS": BaselineSpec(_run_baseline_crossover, {"crossover_type": "gsbx", "alignment": "neuron_similarity"}),
    "gSBX_RB": BaselineSpec(_run_baseline_crossover, {"crossover_type": "gsbx", "alignment": "rebasin"}),

    # --- No-crossover population baselines ---
    # Full EA loop but skip crossover/donor: each individual is trained in
    # isolation.  No_SGD ≈ thesis "No"; No_Adam isolates optimizer choice.
    "No_SGD":  BaselineSpec(_run_baseline_crossover, {"crossover_type": "none", "alignment": "none", "optimizer_type": "sgd"}),
    "No_Adam": BaselineSpec(_run_baseline_crossover, {"crossover_type": "none", "alignment": "none", "optimizer_type": "adam"}),

    # --- Single-model (non-population) baselines ---
    "SGD":  BaselineSpec(_run_single_model_baseline, {"optimizer_type": "sgd"}),
    "Adam": BaselineSpec(_run_single_model_baseline, {"optimizer_type": "adam"}),
}


def run_experiment(
    name: str,
    n_bits: int = 8,
    problem: str = "parity",
    k_digits: int = 2,
    n_runs: int = 20,
    max_evaluations: int = 1_000_000,
    seed_base: int = 42,
    output_dir: str = "results",
    device: str = "auto",
    _save: bool = True,  # set False to skip writing results JSON
    layer_sizes: list[int] | None = None,
    batch_size: int | None = None,
    preloaded_data: tuple[torch.Tensor, ...] | None = None,
    **method_overrides,
) -> ExperimentResult:
    """Run a named experiment configuration.

    Parameters
    ----------
    name : one of BASELINE_CONFIGS keys.
    n_bits : parity problem size.  Ignored for MNIST / MNIST-parity.
    problem : ``"parity"``, ``"mnist"``, ``"mnist_parity"``, or ``"hiff"``.
    n_runs : number of independent runs.
    max_evaluations : evaluation budget per run.
    seed_base : base seed (run i uses seed_base + i).
    output_dir : directory for saving results.
    device : ``"auto"``, ``"cpu"``, or ``"cuda"``.
    layer_sizes : architecture override (``None`` = auto from problem).
    batch_size : mini-batch size (``None`` = auto from problem spec).
    **method_overrides : any ``ExperimentConfig`` method-hyperparameter
        field name (``rollout_epochs``, ``leiden_resolution``,
        ``use_adamw``, ``warmup_epochs``, ...).  Precedence is
        ``method_overrides`` > ``PROBLEM_METHOD_DEFAULTS[tag]`` >
        ``ExperimentConfig`` dataclass defaults.

    Returns
    -------
    ExperimentResult with all run data.
    """
    if name not in BASELINE_CONFIGS:
        raise ValueError(
            f"Unknown config '{name}'. Choose from: {list(BASELINE_CONFIGS.keys())}"
        )

    spec = resolve_problem(problem, n_bits, k_digits)
    baseline = BASELINE_CONFIGS[name]

    # Merge order: ExperimentConfig dataclass defaults
    #   ← PROBLEM_METHOD_DEFAULTS[tag]  (tuned per-problem)
    #   ← baseline.cfg_overrides        (what defines this variant)
    #   ← method_overrides              (explicit user kwargs; win ties)
    method_defaults = PROBLEM_METHOD_DEFAULTS.get(spec.tag, {})
    resolved_method = {
        **method_defaults,
        **baseline.cfg_overrides,
        **method_overrides,
    }

    cfg = ExperimentConfig(
        name=name,
        problem=problem,
        n_bits=n_bits,
        k_digits=k_digits,
        n_runs=n_runs,
        max_evaluations=max_evaluations,
        seed_base=seed_base,
        output_dir=output_dir,
        device=device,
        layer_sizes=layer_sizes,
        batch_size=batch_size if batch_size is not None else spec.batch_size,
        preloaded_data=preloaded_data,
        **resolved_method,
    )

    result = baseline.runner(cfg, **baseline.runner_kwargs)

    if _save:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tag = _problem_tag(cfg)
        fname = out_path / f"{name}_{tag}.json"
        with open(fname, "w") as f:
            json.dump({
                "name": result.name,
                "problem": result.problem,
                "n_bits": result.n_bits,
                "n_runs": result.n_runs,
                "avg_best_fitness": result.avg_best_fitness,
                "runs": [asdict(r) for r in result.runs],
            }, f, indent=2)
        logger.info("Results saved to %s", fname)

    return result


def run_single_run(
    name: str,
    run_id: int,
    seed_base: int = 42,
    **kwargs,
) -> "RunResult":
    """Run exactly one experimental run and return its RunResult.

    Parameters mirror run_experiment except:
    - ``run_id`` selects which run (seed = seed_base + run_id).
    - n_runs is fixed to 1 internally.
    - Results are not saved; the caller is responsible for persistence.

    Useful for distributing individual runs across workers so that
    multiple runs of the same setting can execute concurrently.
    """
    # Remove n_runs if caller accidentally passed it — we override it.
    kwargs.pop("n_runs", None)
    result = run_experiment(
        name=name,
        n_runs=1,
        seed_base=seed_base + run_id * 100,
        _save=False,
        **kwargs,
    )
    run_result = result.runs[0]
    run_result.run_id = run_id  # restore the true global run index
    return run_result


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main() -> None:
    """Run experiments from the command line."""
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    from src.problem import all_tags, get_problem
    registered_tags = all_tags()

    # Parse simple args: experiment.py <name> <problem_tag|n_bits> [n_runs] [--device DEV]
    if len(sys.argv) < 3:
        print(f"Usage: python -m src.experiment <name> <problem_tag|n_bits> [n_runs] [--device DEV]")
        print(f"Names: {list(BASELINE_CONFIGS.keys())}")
        print(f"Problem tags: {registered_tags}")
        sys.exit(1)

    name = sys.argv[1]
    problem_arg = sys.argv[2]

    # Accept registered tags (e.g. "8bit", "mnist", "mnist_parity", "mnist_parity_3") or
    # bare bit-counts (e.g. "8") for backwards compatibility.
    k_digits = 2
    if problem_arg in registered_tags:
        spec = get_problem(problem_arg)
        if problem_arg.endswith("bit"):
            problem = "parity"
            n_bits = spec.layer_sizes[0]
        elif problem_arg.startswith("mnist_parity"):
            problem = "mnist_parity"
            n_bits = 0
            k_digits = int(problem_arg.split("_")[-1]) if problem_arg != "mnist_parity" else 2
        else:
            problem = problem_arg
            n_bits = 0
    else:
        problem = "parity"
        n_bits = int(problem_arg)

    n_runs = 20
    device = "auto"

    # Parse optional args
    i = 3
    while i < len(sys.argv):
        if sys.argv[i] == "--device" and i + 1 < len(sys.argv):
            device = sys.argv[i + 1]
            i += 2
        else:
            n_runs = int(sys.argv[i])
            i += 1

    result = run_experiment(
        name=name, n_bits=n_bits, problem=problem, k_digits=k_digits,
        n_runs=n_runs, device=device,
    )
    print(result.summary())


if __name__ == "__main__":
    main()
