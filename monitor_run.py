#!/usr/bin/env python3
"""Run an experiment while logging GPU + CPU memory every 5 seconds."""

import os
import sys
import threading
import time
import traceback

import psutil
import torch


def memory_monitor(interval: float = 5.0, stop_event: threading.Event = None):
    """Print GPU and CPU memory usage periodically."""
    proc = psutil.Process(os.getpid())
    peak_gpu = 0.0
    peak_cpu = 0.0

    print(f"{'elapsed':>8s}  {'GPU used':>10s}  {'GPU peak':>10s}  {'CPU RSS':>10s}  {'CPU peak':>10s}")
    print("-" * 60)

    t0 = time.time()
    while not stop_event.is_set():
        elapsed = time.time() - t0

        # GPU memory
        if torch.cuda.is_available():
            gpu_mb = torch.cuda.memory_allocated() / 1024 ** 2
            gpu_reserved_mb = torch.cuda.memory_reserved() / 1024 ** 2
            peak_gpu = max(peak_gpu, gpu_reserved_mb)
        else:
            gpu_mb = 0.0
            gpu_reserved_mb = 0.0

        # CPU memory
        cpu_mb = proc.memory_info().rss / 1024 ** 2
        peak_cpu = max(peak_cpu, cpu_mb)

        print(
            f"{elapsed:7.0f}s  {gpu_reserved_mb:8.1f} MB  {peak_gpu:8.1f} MB  "
            f"{cpu_mb:8.1f} MB  {peak_cpu:8.1f} MB"
        )
        sys.stdout.flush()

        stop_event.wait(interval)

    # Final summary
    print("-" * 60)
    print(f"PEAK GPU reserved: {peak_gpu:.1f} MB")
    print(f"PEAK CPU RSS:      {peak_cpu:.1f} MB")


def main():
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from src.experiment import run_experiment

    from src.problem import all_tags, get_problem, resolve_problem

    # Parse: monitor_run.py <config> <problem_tag|n_bits> [n_runs]
    config_name = sys.argv[1] if len(sys.argv) > 1 else "MOD_NS"
    problem_arg = sys.argv[2] if len(sys.argv) > 2 else "8bit"
    n_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 2

    registered = all_tags()
    if problem_arg in registered:
        spec = get_problem(problem_arg)
        prob = "parity" if problem_arg.endswith("bit") else problem_arg
        n_bits = spec.layer_sizes[0] if prob == "parity" else 0
    else:
        prob = "parity"
        n_bits = int(problem_arg)
        spec = resolve_problem(prob, n_bits)

    print(f"\n=== Memory-monitored run: {config_name} / {spec.display_name} / {n_runs} runs ===\n")

    stop = threading.Event()
    monitor = threading.Thread(target=memory_monitor, args=(5.0, stop), daemon=True)
    monitor.start()

    try:
        result = run_experiment(
            name=config_name,
            problem=prob,
            n_bits=n_bits,
            n_runs=n_runs,
            device="auto",
            output_dir="results_monitor",
        )
        print(f"\n{result.summary()}")
    except Exception:
        traceback.print_exc()
    finally:
        stop.set()
        monitor.join(timeout=10)


if __name__ == "__main__":
    main()
