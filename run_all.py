#!/usr/bin/env python3
"""Run experiment jobs concurrently across a worker pool.

Each run is an independent job, so multiple runs of the same setting can
execute concurrently.  Results are saved to:
    results/<name>_<tag>/run_<id>.json

To combine runs and generate plots, run aggregate.py afterwards:
    python aggregate.py

Usage:
    python run_all.py                      # run all with auto worker count
    python run_all.py --mnist              # only MNIST, defaults to cuda
    python run_all.py --workers 8          # use 8 parallel workers
    python run_all.py --skip-existing      # skip runs with existing result files
    python run_all.py --device cuda        # run on GPU
    python run_all.py --problems 8bit mnist  # only run specific problems
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

logger = logging.getLogger(__name__)

CONFIGS = [
    "MOD_NS", "MOD_RB", "MOD_RB_NT", "MOD_RB_FT", "MOD_RB_ST", "MOD", "Uniform_RB", "Uniform",
    "No_Adam", "gSBX_RB", "gSBX", "SGD", "Adam"
]
from src.problem import all_tags as _all_tags
PROBLEM_TAGS = _all_tags()
RESULTS_DIR = "results"
N_RUNS = 20
MAX_EVALS = 15000

# Preloaded datasets — set in parent before fork, inherited by workers.
# Workers read these instead of loading their own copy (~300 MB saved each).
_PRELOADED: dict[str, tuple] = {}


def _problem_kwargs(tag: str) -> dict:
    """Convert a problem tag to run_experiment keyword arguments."""
    from src.problem import get_problem
    spec = get_problem(tag)
    if tag.endswith("bit"):
        return {"problem": "parity", "n_bits": spec.layer_sizes[0], "k_digits": 2}
    if tag.startswith("mnist_parity"):
        k = int(tag.split("_")[-1]) if tag != "mnist_parity" else 2
        return {"problem": "mnist_parity", "n_bits": 0, "k_digits": k}
    return {"problem": tag, "n_bits": 0, "k_digits": 2}


def _run_one(
    name: str,
    problem_tag: str,
    run_id: int,
    n_runs_total: int,
    max_evals: int,
    device: str,
) -> dict:
    """Run a single experimental run in a worker process.

    Saves the result to results/<name>_<tag>/run_<id>.json and returns a
    summary dict.
    """
    import torch
    from src.experiment import run_single_run

    # Limit each worker to 1 thread to avoid oversubscription
    torch.set_num_threads(1)

    kwargs = _problem_kwargs(problem_tag)
    preloaded = _PRELOADED.get(problem_tag)

    run_dir = Path(RESULTS_DIR) / f"{name}_{problem_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_file = run_dir / f"run_{run_id:02d}.json"

    t0 = time.time()
    run_result = run_single_run(
        name=name,
        run_id=run_id,
        max_evaluations=max_evals,
        device=device,
        preloaded_data=preloaded,
        **kwargs,
    )
    elapsed = time.time() - t0

    # Persist this run's result immediately so progress survives interruption
    with open(run_file, "w") as f:
        json.dump(asdict(run_result), f, indent=2)

    return {
        "name": name,
        "problem_tag": problem_tag,
        "run_id": run_id,
        "fitness": run_result.best_fitness,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all MAGD experiments concurrently and plot results.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose per-run result files already exist.")
    parser.add_argument("--n-runs", type=int, default=N_RUNS, help=f"Number of runs per config (default: {N_RUNS}).")
    parser.add_argument("--max-evals", type=int, default=MAX_EVALS, help=f"Evaluation budget per run (default: {MAX_EVALS}).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda (default: auto).")
    parser.add_argument(
        "--problems", nargs="*", default=None,
        help=f"Problem tags to run (default: all). Choices: {PROBLEM_TAGS}",
    )
    parser.add_argument(
        "--mnist", action="store_true",
        help="Shorthand for --problems mnist --device cuda.",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel workers (default: auto = CPU count - 2, min 1).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.mnist:
        problem_tags = ["mnist"]
    elif args.problems:
        problem_tags = args.problems
    else:
        problem_tags = PROBLEM_TAGS

    # Build job list: one job per (name, tag, run_id)
    jobs: list[tuple[str, str, int]] = []
    for tag in problem_tags:
        for name in CONFIGS:
            for run_id in range(args.n_runs):
                run_file = Path(RESULTS_DIR) / f"{name}_{tag}" / f"run_{run_id:02d}.json"
                if args.skip_existing and run_file.exists():
                    logger.info("SKIP %s %s run %02d (exists)", name, tag, run_id)
                    continue
                jobs.append((name, tag, run_id))

    if not jobs:
        logger.info("Nothing to run -- all results exist.")
        return

    n_workers = args.workers if args.workers > 0 else min(4, max(1, os.cpu_count() - 2))
    n_workers = min(n_workers, len(jobs))

    # --- Preload datasets BEFORE forking workers ---
    # Workers inherit _PRELOADED via fork COW, avoiding redundant
    # copies of large datasets (~300 MB per worker for MNIST).
    # IMPORTANT: do NOT initialise CUDA here — each worker must
    # create its own CUDA context after fork.
    needed_tags = {tag for _, tag, _ in jobs}
    from src.problem import get_problem
    for tag in needed_tags:
        spec = get_problem(tag)
        logger.info("Preloading '%s' dataset (shared across %d workers)...", tag, n_workers)
        (tr_d, tr_l), (v_d, v_l), (te_d, te_l) = spec.load_data()
        _PRELOADED[tag] = (
            tr_d, tr_l,
            v_d, v_l,
            te_d if te_d is not None else tr_d,
            te_l if te_l is not None else tr_l,
        )  # CPU tensors

    logger.info(
        "Running %d runs across %d workers (%d settings x %d runs, %d max evals, device=%s)",
        len(jobs), n_workers,
        len({(n, t) for n, t, _ in jobs}), args.n_runs,
        args.max_evals, args.device,
    )

    t_start = time.time()
    done = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(
                _run_one, name, tag, run_id, args.n_runs, args.max_evals, args.device,
            ): (name, tag, run_id)
            for name, tag, run_id in jobs
        }
        for future in as_completed(futures):
            done += 1
            name, tag, run_id = futures[future]
            try:
                info = future.result()
                logger.info(
                    "[%d/%d] DONE  %s %s run %02d: fitness=%.6f (%.1fs)",
                    done, len(jobs), info["name"], info["problem_tag"],
                    info["run_id"], info["fitness"], info["elapsed"],
                )
            except Exception:
                logger.exception(
                    "[%d/%d] FAILED %s %s run %02d", done, len(jobs), name, tag, run_id,
                )

    total_time = time.time() - t_start
    logger.info("All runs finished in %.1fs (%.1f min)", total_time, total_time / 60)
    logger.info("Run 'python aggregate.py' to combine results and generate plots.")


if __name__ == "__main__":
    main()
