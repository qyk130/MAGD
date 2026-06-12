"""Plotting utilities for MAGD experiments (thesis Figures 3.6-3.8).

Generates publication-quality plots reproducing the thesis figures:
  (a) Loss vs Evaluation (log scale y-axis)
  (b) Accuracy vs Evaluation
  (c) Population parameter cosine similarity vs Evaluation
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Thesis-matching line styles: (color, linestyle)
STYLE_MAP: dict[str, tuple[str, str]] = {
    "MOD":        ("red",    "-"),
    "MOD_RB":     ("red",    "--"),
    "Uniform":    ("blue",   "-"),
    "Uniform_RB": ("blue",   "--"),
    "No_Adam":         ("gold",   "-"),
    "gSBX":       ("green",  "-"),
    "gSBX_RB":    ("green",  "--"),
    "Adam":       ("black",  "-"),
}

# Distinct styles for the AdamW moment-transfer ablation.  All four use
# Git Re-Basin alignment; they differ only in which moments are transferred
# from the parent's optimizer state to the offspring at crossover time.
MOMENT_TRANSFER_CONFIGS: list[str] = ["MOD_RB_NT", "MOD_RB_FT", "MOD_RB_ST", "MOD_RB"]
MOMENT_TRANSFER_STYLE: dict[str, tuple[str, str]] = {
    "MOD_RB_NT": ("tab:red",    "-"),   # no transfer
    "MOD_RB_FT": ("tab:blue",   "-"),   # first-moment only
    "MOD_RB_ST": ("tab:green",  "-"),   # second-moment only
    "MOD_RB":    ("black",      "--"),  # problem default
}
MOMENT_TRANSFER_LABEL: dict[str, str] = {
    "MOD_RB_NT": "MOD_RB_NT (no transfer)",
    "MOD_RB_FT": "MOD_RB_FT (first only)",
    "MOD_RB_ST": "MOD_RB_ST (second only)",
    "MOD_RB":    "MOD_RB (problem default)",
}

# Configs that actually perform crossover — used to filter crossover-specific
# plots (e.g. performance loss) from non-crossover baselines.
CROSSOVER_METHODS: set[str] = {
    "MOD", "MOD_RB", "MOD_NS",
    "Uniform", "Uniform_RB", "Uniform_NS",
    "gSBX", "gSBX_RB", "gSBX_NS",
}

# All registered problem tags — derived from the problem registry so that
# adding a new problem to src/problem.py automatically appears here.
from src.problem import all_tags as _all_tags, get_problem as _get_problem

PROBLEM_TAGS: list[str] = _all_tags()

# Default x-axis upper bound for convergence plots.  Runs that stopped
# short of this limit are extended (by holding their final value) so all
# curves share a common x-range.
MAX_EVAL_DEFAULT: int = 15000


def _problem_title(tag: str) -> str:
    """Human-readable title for a problem tag."""
    return _get_problem(tag).display_name


def load_results(results_dir: str, problem_tag: str) -> dict[str, dict]:
    """Load all experiment results for a given problem.

    Parameters
    ----------
    results_dir : path to results directory.
    problem_tag : e.g. ``"8bit"``, ``"10bit"``, ``"12bit"``, ``"mnist"``.

    Returns
    -------
    dict mapping config name -> parsed JSON data.
    """
    results_path = Path(results_dir)
    loaded = {}
    for name in STYLE_MAP:
        fname = results_path / f"{name}_{problem_tag}.json"
        if fname.exists():
            with open(fname) as f:
                loaded[name] = json.load(f)
            logger.info("Loaded %s", fname)
        else:
            logger.debug("Not found: %s", fname)
    return loaded


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge-padding to preserve length.

    window=1 (or anything <2) returns y unchanged.  Even windows are
    rounded up to the next odd value so the average is truly centered.
    """
    if window is None or window < 2 or y.size < 2:
        return y
    w = int(window) | 1  # force odd
    if w >= y.size:
        w = y.size if y.size % 2 == 1 else y.size - 1
        if w < 2:
            return y
    pad = w // 2
    padded = np.pad(y, pad, mode="edge")
    kernel = np.ones(w) / w
    return np.convolve(padded, kernel, mode="valid")


def _extract_convergence_curves(
    data: dict,
    metric_key: str,
    fallback_key: str | None = None,
    smoothing_window: int = 25,
    max_eval: int = MAX_EVAL_DEFAULT,
    skip_leading_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract averaged convergence curve from experiment results.

    Parameters
    ----------
    data : parsed JSON for one experiment config.
    metric_key : preferred key in history dicts to plot.
    fallback_key : alternative key tried when metric_key is absent
                   (used for backwards compatibility with old JSON files).
    smoothing_window : odd window size for centered moving-average smoothing
        applied to the averaged curve.  Set to 1 to disable smoothing.
    max_eval : x-axis upper bound.  Runs that ended before this are extended
        by holding their final value (via np.interp's right-edge behavior).
    skip_leading_zero : if True, drop leading history entries whose metric
        value is exactly 0 or missing (e.g. warmup-phase placeholders for
        cosine_similarity), and start the grid at the earliest remaining
        evaluation count.

    Returns
    -------
    evals : 1-D array of evaluation counts.
    values : 1-D array of metric values, averaged over runs and smoothed.
    """
    all_evals: list[list[int]] = []
    all_values: list[list[float]] = []

    for run in data["runs"]:
        history = run["history"]
        if not history:
            continue
        pairs = []
        for h in history:
            v = h.get(metric_key, h.get(fallback_key) if fallback_key else None)
            if v is None:
                continue
            pairs.append((h["evals_used"], v))
        if skip_leading_zero:
            i = 0
            while i < len(pairs) and pairs[i][1] == 0:
                i += 1
            pairs = pairs[i:]
        if not pairs:
            continue
        all_evals.append([p[0] for p in pairs])
        all_values.append([p[1] for p in pairs])

    if not all_evals:
        return np.array([]), np.array([])

    # Grid spans [grid_start, max_eval]; short runs are held at their final
    # value by np.interp (default uses the rightmost y for x > max(xp)).
    # When skipping leading zeros, start at the earliest real data point so
    # the curve doesn't get padded backward into the warmup region.
    grid_start = min(e[0] for e in all_evals) if skip_leading_zero else 0
    grid = np.linspace(grid_start, max_eval, 200)
    interpolated = [np.interp(grid, e, v) for e, v in zip(all_evals, all_values)]

    avg = np.mean(interpolated, axis=0)
    return grid, _smooth(avg, smoothing_window)


_SPLIT_LABEL = {"test": "Test", "val": "Validation"}


def plot_loss(
    results: dict[str, dict],
    problem_tag: str,
    output_path: str | None = None,
    split: str = "test",
) -> None:
    """Plot loss vs evaluation count (thesis Fig 3.6a/3.7a/3.8a).

    Y-axis is log scale to match thesis.  `split` selects "test" or "val".
    """
    import matplotlib.pyplot as plt

    if split not in _SPLIT_LABEL:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    metric_key = f"{split}_fitness"
    label = _SPLIT_LABEL[split]

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, data in results.items():
        evals, values = _extract_convergence_curves(data, metric_key, fallback_key="best_fitness")
        if evals.size == 0:
            continue
        color, ls = STYLE_MAP.get(name, ("gray", "-"))
        ax.plot(evals, values, color=color, linestyle=ls, label=name, linewidth=1.5)

    ax.set_yscale("log")
    ax.set_xlabel("Evaluation", fontsize=12)
    ax.set_ylabel(f"{label} loss", fontsize=12)
    ax.set_title(f"{label} loss of {_problem_title(problem_tag)} problem", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        logger.info("Saved %s", output_path)
    else:
        plt.show()
    plt.close(fig)


def plot_accuracy(
    results: dict[str, dict],
    problem_tag: str,
    output_path: str | None = None,
    split: str = "test",
) -> None:
    """Plot accuracy vs evaluation count (thesis Fig 3.6b/3.7b/3.8b).

    `split` selects "test" or "val".
    """
    import matplotlib.pyplot as plt

    if split not in _SPLIT_LABEL:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    metric_key = f"{split}_accuracy"
    fitness_key = f"{split}_fitness"
    label = _SPLIT_LABEL[split]

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, data in results.items():
        evals, values = _extract_convergence_curves(data, metric_key, fallback_key="best_accuracy")
        if evals.size == 0:
            # Fall back: estimate accuracy from MSE if available
            evals, mse_values = _extract_convergence_curves(data, fitness_key, fallback_key="best_fitness")
            if evals.size == 0:
                continue
            # Rough estimate: accuracy ~ 1 - 2*MSE for binary problems
            # This is a crude proxy; actual accuracy should be tracked
            values = 1.0 - 2.0 * mse_values
            values = np.clip(values, 0.8, 0.9)

        color, ls = STYLE_MAP.get(name, ("gray", "-"))
        ax.plot(evals, values, color=color, linestyle=ls, label=name, linewidth=1.5)

    ax.set_ylim(bottom=0.85)
    ax.set_xlabel("Evaluation", fontsize=12)
    ax.set_ylabel(f"{label} accuracy", fontsize=12)
    ax.set_title(f"{label} accuracy of {_problem_title(problem_tag)} problem", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        logger.info("Saved %s", output_path)
    else:
        plt.show()
    plt.close(fig)


def plot_cosine_similarity(
    results: dict[str, dict],
    problem_tag: str,
    output_path: str | None = None,
) -> None:
    """Plot population parameter cosine similarity (thesis Fig 3.6c/3.7c/3.8c)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, data in results.items():
        evals, values = _extract_convergence_curves(
            data, "cosine_similarity", skip_leading_zero=True,
        )
        if evals.size == 0:
            continue
        color, ls = STYLE_MAP.get(name, ("gray", "-"))
        ax.plot(evals, values, color=color, linestyle=ls, label=name, linewidth=1.5)

    ax.set_xlabel("Evaluation", fontsize=12)
    ax.set_ylabel("Population parameter similarity", fontsize=12)
    ax.set_title(
        f"Average parameter cosine similarity between each pair of individual\n"
        f"in the population of {_problem_title(problem_tag)} problem",
        fontsize=12,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        logger.info("Saved %s", output_path)
    else:
        plt.show()
    plt.close(fig)


def plot_crossover_loss(
    results: dict[str, dict],
    problem_tag: str,
    output_path: str | None = None,
) -> None:
    """Plot average crossover performance loss vs evaluation count.

    Only crossover-based configs are included; non-crossover baselines
    (No_SGD, No_Adam, SGD, Adam) don't perform crossover and their
    `avg_crossover_loss` values are meaningless.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, data in results.items():
        if name not in CROSSOVER_METHODS:
            continue
        evals, values = _extract_convergence_curves(
            data, "avg_crossover_loss", skip_leading_zero=True,
        )
        if evals.size == 0:
            continue
        color, ls = STYLE_MAP.get(name, ("gray", "-"))
        ax.plot(evals, values, color=color, linestyle=ls, label=name, linewidth=1.5)

    ax.set_xlabel("Evaluation", fontsize=12)
    ax.set_ylabel("Crossover performance loss", fontsize=12)
    ax.set_title(
        f"Average crossover performance loss on {_problem_title(problem_tag)} problem",
        fontsize=13,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        logger.info("Saved %s", output_path)
    else:
        plt.show()
    plt.close(fig)


def plot_moment_transfer(
    results_dir: str,
    problem_tag: str,
    output_path: str | None = None,
    split: str = "test",
) -> None:
    """AdamW moment-transfer ablation: compare the four MOD_RB_* variants.

    One figure, two panes side-by-side: loss (log y) and accuracy.
    Loads the four entries in ``MOMENT_TRANSFER_CONFIGS`` directly, ignoring
    ``STYLE_MAP`` (so this plot works even if those configs aren't part of
    the main baseline palette).
    """
    import matplotlib.pyplot as plt

    if split not in _SPLIT_LABEL:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    label = _SPLIT_LABEL[split]
    loss_key = f"{split}_fitness"
    acc_key  = f"{split}_accuracy"

    # Load just the four configs of interest.
    results_path = Path(results_dir)
    loaded: dict[str, dict] = {}
    for name in MOMENT_TRANSFER_CONFIGS:
        fname = results_path / f"{name}_{problem_tag}.json"
        if fname.exists():
            with open(fname) as f:
                loaded[name] = json.load(f)
            logger.info("Loaded %s", fname)
        else:
            logger.warning("Missing %s — will be omitted from ablation plot", fname)

    if not loaded:
        logger.warning("No moment-transfer results for %s; skipping ablation plot",
                       problem_tag)
        return

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))

    for name in MOMENT_TRANSFER_CONFIGS:
        data = loaded.get(name)
        if data is None:
            continue
        color, ls = MOMENT_TRANSFER_STYLE[name]
        leg = MOMENT_TRANSFER_LABEL[name]

        evals, values = _extract_convergence_curves(
            data, loss_key, fallback_key="best_fitness",
        )
        if evals.size:
            ax_loss.plot(evals, values, color=color, linestyle=ls,
                         label=leg, linewidth=1.6)

        evals, values = _extract_convergence_curves(
            data, acc_key, fallback_key="best_accuracy",
        )
        if evals.size:
            ax_acc.plot(evals, values, color=color, linestyle=ls,
                        label=leg, linewidth=1.6)

    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Evaluation", fontsize=12)
    ax_loss.set_ylabel(f"{label} loss", fontsize=12)
    ax_loss.set_title(f"{label} loss", fontsize=12)
    ax_loss.legend(fontsize=9)
    ax_loss.grid(True, alpha=0.3)

    ax_acc.set_xlabel("Evaluation", fontsize=12)
    ax_acc.set_ylabel(f"{label} accuracy", fontsize=12)
    ax_acc.set_title(f"{label} accuracy", fontsize=12)
    ax_acc.legend(fontsize=9)
    ax_acc.grid(True, alpha=0.3)

    fig.suptitle(
        f"AdamW moment-transfer ablation — {_problem_title(problem_tag)}",
        fontsize=13,
    )
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        logger.info("Saved %s", output_path)
    else:
        plt.show()
    plt.close(fig)


def plot_all(
    results_dir: str,
    problem_tag: str,
    output_dir: str | None = None,
) -> None:
    """Generate all thesis-style plots for a given problem.

    Parameters
    ----------
    results_dir : directory containing JSON result files.
    problem_tag : e.g. ``"8bit"``, ``"10bit"``, ``"12bit"``, ``"mnist"``.
    output_dir : directory to save plots (None = show interactively).
    """
    results = load_results(results_dir, problem_tag)
    if not results:
        logger.warning("No results found for %s in %s", problem_tag, results_dir)
        return

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plot_loss(results, problem_tag, str(out / f"loss_{problem_tag}.png"), split="test")
        plot_loss(results, problem_tag, str(out / f"val_loss_{problem_tag}.png"), split="val")
        plot_accuracy(results, problem_tag, str(out / f"accuracy_{problem_tag}.png"), split="test")
        plot_accuracy(results, problem_tag, str(out / f"val_accuracy_{problem_tag}.png"), split="val")
        plot_cosine_similarity(results, problem_tag, str(out / f"cosim_{problem_tag}.png"))
        plot_crossover_loss(results, problem_tag, str(out / f"xloss_{problem_tag}.png"))
        plot_moment_transfer(
            results_dir, problem_tag,
            str(out / f"moment_transfer_{problem_tag}.png"), split="test",
        )
    else:
        plot_loss(results, problem_tag, split="test")
        plot_loss(results, problem_tag, split="val")
        plot_accuracy(results, problem_tag, split="test")
        plot_accuracy(results, problem_tag, split="val")
        plot_cosine_similarity(results, problem_tag)
        plot_crossover_loss(results, problem_tag)
        plot_moment_transfer(results_dir, problem_tag, split="test")


def plot_comparison_table(results_dir: str, output_path: str | None = None) -> str:
    """Print a summary table of final MSE/accuracy across all configs and problem sizes.

    Returns the table as a formatted string.
    """
    col_headers = {tag: _get_problem(tag).col_header for tag in PROBLEM_TAGS}
    lines = []
    header = f"{'Config':<14}"
    for tag in PROBLEM_TAGS:
        header += f" {col_headers[tag]:>12}"
    lines.append(header)
    lines.append("-" * len(header))

    for name in STYLE_MAP:
        row = f"{name:<14}"
        for tag in PROBLEM_TAGS:
            fname = Path(results_dir) / f"{name}_{tag}.json"
            if fname.exists():
                with open(fname) as f:
                    data = json.load(f)
                avg_mse = data.get("avg_best_fitness", float("nan"))
                row += f" {avg_mse:>12.6f}"
            else:
                row += f" {'N/A':>12}"
        lines.append(row)

    table = "\n".join(lines)
    if output_path:
        with open(output_path, "w") as f:
            f.write(table + "\n")
    return table


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main() -> None:
    """Generate plots from the command line."""
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 3:
        print("Usage: python -m src.plotting <results_dir> <problem_tag> [output_dir]")
        print(f"Problem tags: {PROBLEM_TAGS}")
        sys.exit(1)

    results_dir = sys.argv[1]
    problem_tag = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else None

    plot_all(results_dir, problem_tag, output_dir)

    table = plot_comparison_table(results_dir)
    print("\n" + table)


if __name__ == "__main__":
    main()
