"""Tests for src/magd.py — Algorithm 3.5 (main MAGD loop)."""

import pytest
import torch

from src.config import MAGDConfig
from src.roem import ROEMConfig
from src.magd import run_magd, GenerationStats
from src.network import FeedForwardNet


# ── Helpers ──────────────────────────────────────────────────────────

def _small_config(**overrides) -> MAGDConfig:
    """Config for fast tests: tiny network, small budget."""
    defaults = dict(
        layer_sizes=[4, 4, 1],
        population_size=3,
        max_evaluations=2000,
        alignment="rebasin",
        roem=ROEMConfig(
            rollout_epochs=1,
            rollout_lr=0.1,
            finetune_epochs=2,
            finetune_lr=0.01,
            batch_size=8,
        ),
        seed=42,
    )
    defaults.update(overrides)
    return MAGDConfig(**defaults)


@pytest.fixture
def easy_data():
    """Linearly separable 4-dim data."""
    torch.manual_seed(0)
    x = torch.randn(32, 4)
    y = (x.sum(dim=1, keepdim=True) > 0).float()
    return x, y


# ── Basic contract ──────────────────────────────────────────────────

class TestBasicContract:
    def test_returns_network_and_history(self, easy_data):
        x, y = easy_data
        cfg = _small_config()
        best, history = run_magd(x, y, cfg)
        assert isinstance(best, FeedForwardNet)
        assert isinstance(history, list)
        assert len(history) > 0

    def test_history_entries_are_stats(self, easy_data):
        x, y = easy_data
        cfg = _small_config()
        _, history = run_magd(x, y, cfg)
        for s in history:
            assert isinstance(s, GenerationStats)
            assert s.evals_used > 0
            assert s.val_fitness >= 0
            assert s.avg_fitness >= 0
            assert -1.0 <= s.cosine_similarity <= 1.0

    def test_best_has_correct_architecture(self, easy_data):
        x, y = easy_data
        cfg = _small_config(layer_sizes=[4, 3, 2, 1])
        best, _ = run_magd(x, y, cfg)
        assert best.layer_sizes == [4, 3, 2, 1]


# ── Budget enforcement ──────────────────────────────────────────────

class TestBudgetEnforcement:
    def test_respects_max_evaluations(self, easy_data):
        x, y = easy_data
        cfg = _small_config(max_evaluations=1000)
        _, history = run_magd(x, y, cfg)
        # Last recorded evals should be near the budget
        assert history[-1].evals_used >= 500  # at least ran some
        # Should not massively overshoot (allow some slack for last ROEM call)
        assert history[-1].evals_used < 5000

    def test_larger_budget_runs_longer(self, easy_data):
        x, y = easy_data
        _, h1 = run_magd(x, y, _small_config(max_evaluations=1000))
        _, h2 = run_magd(x, y, _small_config(max_evaluations=3000))
        assert h2[-1].evals_used > h1[-1].evals_used


# ── Fitness improvement ─────────────────────────────────────────────

class TestFitnessImprovement:
    def test_fitness_improves_over_time(self, easy_data):
        x, y = easy_data
        cfg = _small_config(max_evaluations=5000)
        _, history = run_magd(x, y, cfg)
        # Best fitness at end should be <= best at start
        assert history[-1].val_fitness <= history[0].val_fitness

    def test_best_network_has_good_fitness(self, easy_data):
        x, y = easy_data
        cfg = _small_config(max_evaluations=5000)
        best, _ = run_magd(x, y, cfg)
        mse = best.evaluate(x, y)
        # Should be noticeably better than random (~0.25 for balanced binary)
        assert mse < 0.25


# ── Neuron similarity toggle ───────────────────────────────────────

class TestAlignmentToggle:
    def test_runs_without_alignment(self, easy_data):
        x, y = easy_data
        cfg = _small_config(alignment="none")
        best, history = run_magd(x, y, cfg)
        assert isinstance(best, FeedForwardNet)
        assert len(history) > 0

    def test_runs_with_ns(self, easy_data):
        x, y = easy_data
        cfg = _small_config(alignment="neuron_similarity")
        best, history = run_magd(x, y, cfg)
        assert isinstance(best, FeedForwardNet)
        assert len(history) > 0

    def test_runs_with_rebasin(self, easy_data):
        x, y = easy_data
        cfg = _small_config(alignment="rebasin")
        best, history = run_magd(x, y, cfg)
        assert isinstance(best, FeedForwardNet)
        assert len(history) > 0


# ── Seed reproducibility ───────────────────────────────────────────

class TestReproducibility:
    def test_same_seed_same_result(self, easy_data):
        x, y = easy_data
        cfg1 = _small_config(seed=123, max_evaluations=1500)
        cfg2 = _small_config(seed=123, max_evaluations=1500)
        best1, _ = run_magd(x, y, cfg1)
        best2, _ = run_magd(x, y, cfg2)
        assert torch.allclose(best1.get_weights(), best2.get_weights())

    def test_different_seeds_different_results(self, easy_data):
        x, y = easy_data
        cfg1 = _small_config(seed=1, max_evaluations=1500)
        cfg2 = _small_config(seed=2, max_evaluations=1500)
        best1, _ = run_magd(x, y, cfg1)
        best2, _ = run_magd(x, y, cfg2)
        assert not torch.allclose(best1.get_weights(), best2.get_weights())


# ── Callback / early stopping ──────────────────────────────────────

class TestCallback:
    def test_callback_invoked(self, easy_data):
        x, y = easy_data
        cfg = _small_config(max_evaluations=3000)
        invocations = []

        def cb(pop, stats):
            invocations.append(stats)
            return False

        run_magd(x, y, cfg, callback=cb)
        assert len(invocations) > 0

    def test_early_stop(self, easy_data):
        x, y = easy_data
        cfg = _small_config(max_evaluations=50000)

        def stop_early(pop, stats):
            return stats.evals_used >= 2000

        _, history = run_magd(x, y, cfg, callback=stop_early)
        assert history[-1].evals_used < 50000


# ── Default config ──────────────────────────────────────────────────

class TestDefaultConfig:
    def test_default_config_matches_thesis(self):
        cfg = MAGDConfig()
        assert cfg.layer_sizes == [8, 8, 8, 8, 1]
        assert cfg.population_size == 10
        assert cfg.max_evaluations == 1_000_000
        assert cfg.alignment == "none"
        assert cfg.roem.rollout_epochs == 5
        assert cfg.roem.rollout_lr == 0.1
        assert cfg.roem.finetune_epochs == 100
        assert cfg.roem.finetune_lr == 0.01
        assert cfg.roem.batch_size == 64
