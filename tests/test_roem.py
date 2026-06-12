"""Tests for src/roem.py — Algorithm 3.6 (ROEM)."""

import math

import pytest
import torch

from src.network import FeedForwardNet
from src.roem import roem, ROEMConfig, ROEMResult


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def small_config():
    """Reduced config for fast tests."""
    return ROEMConfig(
        rollout_epochs=2,
        rollout_lr=0.1,
        finetune_epochs=5,
        finetune_lr=0.01,
        batch_size=8,
    )


@pytest.fixture
def xor_data():
    """Simple XOR-like dataset (4 samples, 2 inputs)."""
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
    y = torch.tensor([[0], [1], [1], [0]], dtype=torch.float32)
    return x, y


@pytest.fixture
def small_data():
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    y = (x.sum(dim=1, keepdim=True) > 0).float()
    return x, y


# ── Evaluation counting ─────────────────────────────────────────────

class TestEvalCounting:
    def test_evals_with_single_fos_element(self, xor_data, small_config):
        """Verify exact evaluation count for 1 FOS element."""
        x, y = xor_data
        n = x.size(0)  # 4
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        fos = [[0, 1, 2]]  # single element

        r = roem(p0, p1, fos, x, y, small_config)

        # Expected (1 eval = 1 full dataset pass):
        # 1. Parent eval: 1
        # 2. Per FOS element (1 element):
        #    - rollout: 2 epochs = 2 evals
        #    - eval after rollout: 1
        # 3. Fine-tune: 5 epochs = 5 evals
        # 4. Eval after fine-tune: 1
        # Total: 1 + (2 + 1) + 5 + 1 = 10
        assert r.evals_used == 10

    def test_evals_with_two_fos_elements(self, xor_data, small_config):
        x, y = xor_data
        n = x.size(0)  # 4
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        fos = [[0, 1], [2, 3]]

        r = roem(p0, p1, fos, x, y, small_config)

        # 1. Parent eval: 1
        # 2. FOS element 1: rollout 2 + eval 1 = 3
        # 3. FOS element 2: rollout 2 + eval 1 = 3
        # 4. Fine-tune: 5
        # 5. Eval after fine-tune: 1
        # Total: 1 + 3 + 3 + 5 + 1 = 13
        assert r.evals_used == 13

    def test_evals_scale_with_fos_size(self, xor_data, small_config):
        """More FOS elements → more evaluations."""
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])

        r1 = roem(p0, p1, [[0, 1]], x, y, small_config)
        r3 = roem(p0, p1, [[0], [1], [2]], x, y, small_config)

        assert r3.evals_used > r1.evals_used


# ── Acceptance logic ────────────────────────────────────────────────

class TestAcceptance:
    def test_returns_p0_if_no_improvement(self, small_config):
        """If offspring is worse, return original parent."""
        torch.manual_seed(42)
        # Create a well-trained parent
        p0 = FeedForwardNet([4, 4, 1])
        x = torch.randn(16, 4)
        y = (x.sum(dim=1, keepdim=True) > 0).float()
        p0.train_sgd(x, y, epochs=200, lr=0.01, batch_size=16)

        # Random donor — crossover likely hurts
        p1 = FeedForwardNet([4, 4, 1])

        # Use just 1 index to minimize disruption, but random donor is still bad
        fos = [list(range(p0.num_weights))]
        r = roem(p0, p1, fos, x, y, small_config)

        # Result should be either p0 or an improvement
        result_mse = r.offspring.evaluate(x, y)
        p0_mse = p0.evaluate(x, y)
        assert result_mse <= p0_mse

    def test_can_accept_improvement(self, small_data, small_config):
        """Given a good donor, ROEM should be able to accept an offspring."""
        x, y = small_data
        torch.manual_seed(50)
        # Train a good donor
        p1 = FeedForwardNet([4, 4, 1])
        p1.train_sgd(x, y, epochs=100, lr=0.01, batch_size=8)

        # Fresh (bad) parent
        torch.manual_seed(51)
        p0 = FeedForwardNet([4, 4, 1])

        fos = [list(range(p0.num_weights))]  # full crossover
        r = roem(p0, p1, fos, x, y, small_config)

        # Result should improve on the random parent
        result_mse = r.offspring.evaluate(x, y)
        p0_mse = p0.evaluate(x, y)
        assert result_mse < p0_mse


# ── Output contract ─────────────────────────────────────────────────

class TestOutputContract:
    def test_returns_roem_result(self, xor_data, small_config):
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        r = roem(p0, p1, [[0, 1]], x, y, small_config)
        assert isinstance(r, ROEMResult)
        assert isinstance(r.offspring, FeedForwardNet)
        assert isinstance(r.evals_used, int)
        assert r.evals_used > 0
        assert isinstance(r.rollout_fitness, float)
        assert isinstance(r.parent_fitness, float)
        assert isinstance(r.n_improved, int)
        assert r.n_fos_tried == 1  # one FOS element
        assert r.n_improved <= r.n_fos_tried

    def test_preserves_architecture(self, xor_data, small_config):
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        r = roem(p0, p1, [[0, 1]], x, y, small_config)
        assert r.offspring.layer_sizes == p0.layer_sizes

    def test_does_not_modify_parents(self, xor_data, small_config):
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        w0_before = p0.get_weights().clone()
        w1_before = p1.get_weights().clone()
        roem(p0, p1, [[0, 1]], x, y, small_config)
        assert torch.allclose(p0.get_weights(), w0_before)
        assert torch.allclose(p1.get_weights(), w1_before)

    def test_evals_positive(self, xor_data, small_config):
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        r = roem(p0, p1, [[0]], x, y, small_config)
        assert r.evals_used > 0

    def test_rollout_fitness_is_finite(self, xor_data, small_config):
        x, y = xor_data
        torch.manual_seed(0)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        r = roem(p0, p1, [[0, 1]], x, y, small_config)
        assert math.isfinite(r.rollout_fitness)
        assert r.rollout_fitness >= 0


# ── FOS element selection ───────────────────────────────────────────

class TestFOSSelection:
    def test_best_fos_element_chosen(self, small_config):
        """The offspring from the best rollout should be selected."""
        torch.manual_seed(60)
        x = torch.randn(16, 4)
        y = (x.sum(dim=1, keepdim=True) > 0).float()

        # Train p1 to be good
        p1 = FeedForwardNet([4, 4, 1])
        p1.train_sgd(x, y, epochs=100, lr=0.01, batch_size=8)

        # Fresh p0
        torch.manual_seed(61)
        p0 = FeedForwardNet([4, 4, 1])

        # Two FOS elements: one small (1 weight), one large (most weights)
        n = p0.num_weights
        fos_small = [0]
        fos_large = list(range(1, n))

        # Full crossover with large FOS should be much better
        r = roem(p0, p1, [fos_small, fos_large], x, y, small_config)

        # Result should reflect the better FOS element being chosen
        result_mse = r.offspring.evaluate(x, y)
        p0_mse = p0.evaluate(x, y)
        assert result_mse < p0_mse


# ── Integration with default config ────────────────────────────────

class TestDefaultConfig:
    def test_default_config_values(self):
        cfg = ROEMConfig()
        assert cfg.rollout_epochs == 5
        assert cfg.rollout_lr == 0.1
        assert cfg.finetune_epochs == 100
        assert cfg.finetune_lr == 0.01
        assert cfg.batch_size == 64

    def test_roem_with_default_config(self, xor_data):
        """Ensure ROEM works with thesis default hyperparameters."""
        x, y = xor_data
        torch.manual_seed(70)
        p0 = FeedForwardNet([2, 4, 1])
        p1 = FeedForwardNet([2, 4, 1])
        r = roem(p0, p1, [[0, 1, 2]], x, y)
        assert isinstance(r, ROEMResult)
        assert isinstance(r.offspring, FeedForwardNet)
        assert r.evals_used > 0
