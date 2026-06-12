"""Tests for the experiment runner.

Uses tiny budgets to verify the experiment machinery works,
not to validate algorithm performance.
"""

import pytest
import torch

from src.experiment import (
    ExperimentConfig,
    ExperimentResult,
    RunResult,
    run_experiment,
    run_mod_ns,
    run_mod,
    run_uniform,
    run_no_crossover,
    run_gsbx,
    run_sgd_baseline,
    run_adam_baseline,
    _arch,
    BASELINE_CONFIGS,
)
from src.parity import make_parity_dataset


def _tiny_cfg(name: str, n_bits: int = 3) -> ExperimentConfig:
    """Minimal config for fast testing."""
    return ExperimentConfig(
        name=name,
        n_bits=n_bits,
        n_runs=1,
        max_evaluations=500,
        population_size=3,
        seed_base=0,
        output_dir="/tmp/magd_test_results",
        rollout_epochs=1,
        rollout_lr=0.1,
        finetune_epochs=1,
        finetune_lr=0.01,
        batch_size=8,
    )


class TestArchitecture:
    def test_8bit(self):
        cfg = ExperimentConfig(n_bits=8)
        assert _arch(cfg) == [8, 8, 8, 8, 1]

    def test_10bit(self):
        cfg = ExperimentConfig(n_bits=10)
        assert _arch(cfg) == [10, 8, 8, 8, 1]

    def test_12bit(self):
        cfg = ExperimentConfig(n_bits=12)
        assert _arch(cfg) == [12, 8, 8, 8, 1]

    def test_mnist(self):
        cfg = ExperimentConfig(problem="mnist")
        assert _arch(cfg) == [784, 100, 100, 10]

    def test_custom_layer_sizes(self):
        cfg = ExperimentConfig(layer_sizes=[4, 8, 2])
        assert _arch(cfg) == [4, 8, 2]


class TestExperimentResult:
    def test_avg_mse(self):
        result = ExperimentResult(name="test", n_bits=3, n_runs=2, runs=[
            RunResult(run_id=0, seed=0, best_mse=0.1, evals_used=100, wall_time=1.0),
            RunResult(run_id=1, seed=1, best_mse=0.3, evals_used=100, wall_time=1.0),
        ])
        assert abs(result.avg_best_mse - 0.2) < 1e-10

    def test_summary(self):
        result = ExperimentResult(name="MOD", n_bits=8, n_runs=1, runs=[
            RunResult(run_id=0, seed=0, best_mse=0.1, evals_used=100, wall_time=1.0),
        ])
        s = result.summary()
        assert "MOD" in s
        assert "8-bit" in s


class TestBaselineConfigs:
    def test_all_names_present(self):
        expected = {"MOD_NS", "MOD_RB", "MOD", "Uniform_NS", "Uniform_RB", "Uniform", "No", "gSBX_NS", "gSBX_RB", "gSBX", "SGD", "Adam"}
        assert set(BASELINE_CONFIGS.keys()) == expected


class TestRunModNS:
    def test_runs_and_returns_result(self):
        cfg = _tiny_cfg("MOD_NS")
        result = run_mod_ns(cfg)
        assert isinstance(result, ExperimentResult)
        assert len(result.runs) == 1
        assert result.runs[0].best_mse >= 0.0

    def test_reproducible(self):
        cfg = _tiny_cfg("MOD_NS")
        r1 = run_mod_ns(cfg)
        r2 = run_mod_ns(cfg)
        assert r1.runs[0].best_mse == r2.runs[0].best_mse


class TestRunMod:
    def test_runs_without_ns(self):
        cfg = _tiny_cfg("MOD")
        result = run_mod(cfg)
        assert len(result.runs) == 1
        assert result.runs[0].best_mse >= 0.0


class TestRunUniform:
    def test_uniform(self):
        cfg = _tiny_cfg("Uniform")
        result = run_uniform(cfg, alignment="none")
        assert len(result.runs) == 1

    def test_uniform_ns(self):
        cfg = _tiny_cfg("Uniform_NS")
        result = run_uniform(cfg, alignment="neuron_similarity")
        assert len(result.runs) == 1


class TestRunGSBX:
    def test_gsbx(self):
        cfg = _tiny_cfg("gSBX")
        result = run_gsbx(cfg, alignment="none")
        assert len(result.runs) == 1


class TestRunNoCrossover:
    def test_no_crossover(self):
        cfg = _tiny_cfg("No")
        result = run_no_crossover(cfg)
        assert len(result.runs) == 1


class TestRunSGD:
    def test_sgd_baseline(self):
        cfg = _tiny_cfg("SGD")
        result = run_sgd_baseline(cfg)
        assert len(result.runs) == 1
        assert result.runs[0].best_mse >= 0.0


class TestRunAdam:
    def test_adam_baseline(self):
        cfg = _tiny_cfg("Adam")
        result = run_adam_baseline(cfg)
        assert len(result.runs) == 1
        assert result.runs[0].best_mse >= 0.0


class TestRunExperiment:
    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown config"):
            run_experiment("Nonexistent", n_bits=3, n_runs=1, max_evaluations=100)

    def test_saves_results_file(self, tmp_path):
        result = run_experiment(
            "SGD",
            n_bits=3,
            n_runs=1,
            max_evaluations=200,
            output_dir=str(tmp_path),
        )
        assert (tmp_path / "SGD_3bit.json").exists()
