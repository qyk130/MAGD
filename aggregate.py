#!/usr/bin/env python3
"""Aggregate per-run result files and generate plots.

Each run produced by run_all.py is saved to:
    results/<name>_<tag>/run_<id>.json

This script combines those into:
    results/<name>_<tag>.json

and then generates plots under plots/.

Usage:
    python aggregate.py                       # aggregate all settings, plot all
    python aggregate.py --problems 8bit mnist # only specific problems
    python aggregate.py --n-runs 20           # expect 20 runs per setting
    python aggregate.py --no-plot             # aggregate only, skip plots
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CONFIGS = [
    "MOD_NS", "MOD_RB", "MOD_RB_NT", "MOD_RB_FT", "MOD_RB_ST", "MOD", "Uniform_RB", "Uniform",
    "No_Adam", "gSBX_RB", "gSBX", "SGD", "Adam"
]
from src.problem import all_tags as _all_tags
PROBLEM_TAGS = _all_tags()
RESULTS_DIR = "results"
PLOTS_DIR = "plots"
N_RUNS = 20


def _problem_kwargs(tag: str) -> dict:
    from src.problem import get_problem
    spec = get_problem(tag)
    if tag.endswith("bit"):
        return {"problem": "parity", "n_bits": spec.layer_sizes[0], "k_digits": 2}
    if tag.startswith("mnist_parity"):
        k = int(tag.split("_")[-1]) if tag != "mnist_parity" else 2
        return {"problem": "mnist_parity", "n_bits": 0, "k_digits": k}
    return {"problem": tag, "n_bits": 0, "k_digits": 2}


def aggregate(problem_tags: list[str], n_runs: int, results_dir: str = RESULTS_DIR) -> None:
    """Combine per-run JSON files into <name>_<tag>.json for plotting."""
    results_path = Path(results_dir)
    for tag in problem_tags:
        for name in CONFIGS:
            run_dir = results_path / f"{name}_{tag}"
            if not run_dir.exists():
                continue
            runs = []
            for run_id in range(n_runs):
                run_file = run_dir / f"run_{run_id:02d}.json"
                if run_file.exists():
                    with open(run_file) as f:
                        runs.append(json.load(f))
            if not runs:
                logger.warning("No run files found in %s", run_dir)
                continue

            kwargs = _problem_kwargs(tag)
            combined = {
                "name": name,
                "problem": kwargs.get("problem", "parity"),
                "n_bits": kwargs.get("n_bits", 0),
                "k_digits": kwargs.get("k_digits", 2),
                "n_runs": len(runs),
                "avg_best_fitness": sum(r["best_fitness"] for r in runs) / len(runs),
                "runs": runs,
            }
            out_file = results_path / f"{name}_{tag}.json"
            with open(out_file, "w") as f:
                json.dump(combined, f, indent=2)
            logger.info("Aggregated %d/%d runs → %s", len(runs), n_runs, out_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-run results and generate plots.")
    parser.add_argument(
        "--problems", nargs="*", default=None,
        help=f"Problem tags to aggregate (default: all). Choices: {PROBLEM_TAGS}",
    )
    parser.add_argument(
        "--n-runs", type=int, default=N_RUNS,
        help=f"Expected number of runs per setting (default: {N_RUNS}).",
    )
    parser.add_argument(
        "--results-dir", default=RESULTS_DIR,
        help=f"Directory containing per-run subdirectories (default: {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--plots-dir", default=PLOTS_DIR,
        help=f"Output directory for plots (default: {PLOTS_DIR}).",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Aggregate only; skip plot generation.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    problem_tags = args.problems if args.problems else PROBLEM_TAGS

    logger.info("Aggregating results for: %s", problem_tags)
    aggregate(problem_tags, args.n_runs, results_dir=args.results_dir)

    if not args.no_plot:
        from src.plotting import plot_all, plot_comparison_table

        logger.info("Generating plots...")
        Path(args.plots_dir).mkdir(parents=True, exist_ok=True)
        for tag in problem_tags:
            plot_all(args.results_dir, tag, output_dir=args.plots_dir)
            logger.info("Plots saved for %s", tag)

        table = plot_comparison_table(
            args.results_dir, output_path=str(Path(args.plots_dir) / "summary.txt"),
        )
        print("\n" + table)


if __name__ == "__main__":
    main()
