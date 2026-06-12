"""Run MAGD on the MNIST parity problem.

Each sample is two MNIST images concatenated (1568-d input); the target is the
parity of the two digits' sum: (digit_a + digit_b) % 2.

Architecture: [1568, 300, 100, 1] with ReLU hidden, sigmoid output, MSE loss.
Dataset: 50K train / 10K val pairs from MNIST train; 10K test pairs from MNIST test.

Usage
-----
    python -m scripts.run_mnist_parity [--runs N] [--evals N] [--alignment ALG]

Alignment choices: none | rebasin | neuron_similarity
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

# Ensure project root is on the path when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiment import ExperimentConfig, run_mod, run_mod_rb, run_mod_ns
from src.mnist_parity import make_mnist_parity_splits


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAGD on MNIST parity")
    p.add_argument("--runs",      type=int,   default=5,
                   help="number of independent runs (default: 5)")
    p.add_argument("--evals",     type=int,   default=1_000_000,
                   help="evaluation budget per run (default: 1 000 000)")
    p.add_argument("--alignment", type=str,   default="none",
                   choices=["none", "rebasin", "neuron_similarity"],
                   help="neuron alignment strategy (default: none)")
    p.add_argument("--n-train",   type=int,   default=50_000,
                   help="number of training pairs (default: 50 000)")
    p.add_argument("--n-val",     type=int,   default=10_000,
                   help="number of validation pairs (default: 10 000)")
    p.add_argument("--n-test",    type=int,   default=10_000,
                   help="number of test pairs (default: 10 000)")
    p.add_argument("--seed",      type=int,   default=42,
                   help="base random seed (default: 42)")
    p.add_argument("--output-dir", type=str,  default="results",
                   help="directory for result JSON files (default: results)")
    p.add_argument("--device",    type=str,   default="auto",
                   choices=["auto", "cpu", "cuda"],
                   help="compute device (default: auto)")
    p.add_argument("--warmup-epochs", type=int, default=0,
                   help="Adam warmup epochs before EA loop (default: 0)")
    p.add_argument("--pop-size",  type=int,   default=10,
                   help="population size (default: 10)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device != "auto"
        else "cpu"
    )
    logger.info("Device: %s", device)

    # Pre-load dataset once and share across runs (avoids repeated disk I/O)
    logger.info(
        "Loading MNIST parity dataset (%d train / %d val / %d test pairs) …",
        args.n_train, args.n_val, args.n_test,
    )
    (train_data, train_labels), (val_data, val_labels), (test_data, test_labels) = \
        make_mnist_parity_splits(
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            seed=args.seed,
        )

    # Log label balance
    for split_name, lbl in [("train", train_labels), ("val", val_labels), ("test", test_labels)]:
        frac = lbl.mean().item()
        logger.info("  %s: %.1f%% parity-1", split_name, frac * 100)

    preloaded: tuple[torch.Tensor, ...] = (
        train_data, train_labels,
        val_data, val_labels,
        test_data, test_labels,
    )

    cfg = ExperimentConfig(
        name=f"MAGD_mnist_parity_{args.alignment}",
        problem="mnist_parity",
        n_runs=args.runs,
        max_evaluations=args.evals,
        population_size=args.pop_size,
        seed_base=args.seed,
        output_dir=args.output_dir,
        device=args.device,
        warmup_epochs=args.warmup_epochs,
        preloaded_data=preloaded,
        # ROEM defaults from CLAUDE.md
        rollout_epochs=5,
        rollout_lr=0.1,
        finetune_epochs=100,
        finetune_lr=0.01,
        batch_size=64,
    )

    run_fn = {
        "none":              run_mod,
        "rebasin":           run_mod_rb,
        "neuron_similarity": run_mod_ns,
    }[args.alignment]

    logger.info("Starting %s (%d runs, budget=%d) …", cfg.name, args.runs, args.evals)
    result = run_fn(cfg)

    logger.info("=" * 60)
    logger.info(result.summary())
    for r in result.runs:
        logger.info(
            "  run %2d  val_MSE=%.6f  test_acc=%.4f  evals=%d  wall=%.1fs",
            r.run_id, r.best_mse,
            r.test_accuracy if r.test_accuracy is not None else float("nan"),
            r.evals_used, r.wall_time,
        )


if __name__ == "__main__":
    main()
