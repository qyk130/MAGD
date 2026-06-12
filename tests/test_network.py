"""Tests for src/network.py — FeedForwardNet."""

import math

import pytest
import torch

from src.network import FeedForwardNet


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def net_8bit():
    """Standard 8-bit parity architecture: [8, 8, 8, 8, 1]."""
    torch.manual_seed(42)
    return FeedForwardNet([8, 8, 8, 8, 1])


@pytest.fixture
def dummy_data():
    """Small random dataset for smoke tests."""
    torch.manual_seed(0)
    x = torch.rand(32, 8)
    y = torch.rand(32, 1)
    return x, y


# ── Construction & shape ────────────────────────────────────────────

class TestConstruction:
    def test_layer_sizes_stored(self, net_8bit: FeedForwardNet):
        assert net_8bit.layer_sizes == [8, 8, 8, 8, 1]

    def test_num_layers(self, net_8bit: FeedForwardNet):
        assert len(net_8bit.layers) == 4  # 3 hidden + 1 output

    def test_layer_dimensions(self, net_8bit: FeedForwardNet):
        expected = [(8, 8), (8, 8), (8, 8), (8, 1)]
        for layer, (in_f, out_f) in zip(net_8bit.layers, expected):
            assert layer.in_features == in_f
            assert layer.out_features == out_f

    def test_minimal_network(self):
        net = FeedForwardNet([3, 1])
        assert len(net.layers) == 1

    def test_rejects_single_layer(self):
        with pytest.raises(AssertionError):
            FeedForwardNet([5])


# ── Weight initialisation ──────────────────────────────────────────

class TestWeightInit:
    def test_weights_are_gaussian(self, net_8bit: FeedForwardNet):
        """Rough check: mean ≈ 0, std ≈ 1 for a large-enough net."""
        w = net_8bit.get_weights()
        assert abs(w.mean().item()) < 0.3
        assert abs(w.std().item() - 1.0) < 0.3


# ── Forward pass ────────────────────────────────────────────────────

class TestForward:
    def test_output_shape(self, net_8bit: FeedForwardNet):
        x = torch.randn(16, 8)
        y = net_8bit(x)
        assert y.shape == (16, 1)

    def test_output_sigmoid_range(self, net_8bit: FeedForwardNet):
        x = torch.randn(64, 8)
        y = net_8bit(x)
        assert (y >= 0).all() and (y <= 1).all()

    def test_different_arch(self):
        net = FeedForwardNet([4, 6, 6, 2])
        x = torch.randn(10, 4)
        y = net(x)
        assert y.shape == (10, 2)
        assert (y >= 0).all() and (y <= 1).all()


# ── Flat weight interface ──────────────────────────────────────────

class TestWeightVector:
    def test_num_weights(self, net_8bit: FeedForwardNet):
        # [8,8,8,8,1]: weights + biases
        # Layer 0: 8*8 + 8 = 72
        # Layer 1: 8*8 + 8 = 72
        # Layer 2: 8*8 + 8 = 72
        # Layer 3: 8*1 + 1 = 9
        assert net_8bit.num_weights == 72 + 72 + 72 + 9

    def test_get_weights_shape(self, net_8bit: FeedForwardNet):
        w = net_8bit.get_weights()
        assert w.shape == (net_8bit.num_weights,)

    def test_get_weights_is_copy(self, net_8bit: FeedForwardNet):
        w = net_8bit.get_weights()
        w.zero_()
        w2 = net_8bit.get_weights()
        assert w2.abs().sum() > 0  # original unchanged

    def test_set_weights_roundtrip(self, net_8bit: FeedForwardNet):
        w_orig = net_8bit.get_weights()
        new_w = torch.randn_like(w_orig) * 5
        net_8bit.set_weights(new_w)
        w_back = net_8bit.get_weights()
        assert torch.allclose(new_w, w_back)

    def test_set_weights_wrong_size(self, net_8bit: FeedForwardNet):
        with pytest.raises(AssertionError):
            net_8bit.set_weights(torch.randn(10))

    def test_set_weights_affects_forward(self, net_8bit: FeedForwardNet):
        x = torch.randn(4, 8)
        y1 = net_8bit(x).clone()
        net_8bit.set_weights(torch.randn(net_8bit.num_weights))
        y2 = net_8bit(x)
        assert not torch.allclose(y1, y2)


# ── Activation values ──────────────────────────────────────────────

class TestActivationValues:
    def test_returns_hidden_layers_only(self, net_8bit: FeedForwardNet):
        x = torch.randn(8, 8)
        acts = net_8bit.get_activation_values(x)
        # 3 hidden layers, indexed 1, 2, 3
        assert set(acts.keys()) == {1, 2, 3}

    def test_activation_shapes(self, net_8bit: FeedForwardNet):
        x = torch.randn(16, 8)
        acts = net_8bit.get_activation_values(x)
        assert acts[1].shape == (16, 8)
        assert acts[2].shape == (16, 8)
        assert acts[3].shape == (16, 8)

    def test_activations_are_relu(self, net_8bit: FeedForwardNet):
        """All hidden activations should be >= 0 (ReLU)."""
        x = torch.randn(32, 8)
        acts = net_8bit.get_activation_values(x)
        for layer_idx, a in acts.items():
            assert (a >= 0).all(), f"Layer {layer_idx} has negative activations"

    def test_activations_are_detached(self, net_8bit: FeedForwardNet):
        x = torch.randn(4, 8)
        acts = net_8bit.get_activation_values(x)
        for a in acts.values():
            assert not a.requires_grad


# ── Clone ──────────────────────────────────────────────────────────

class TestClone:
    def test_clone_is_independent(self, net_8bit: FeedForwardNet):
        clone = net_8bit.clone()
        w_orig = net_8bit.get_weights().clone()
        clone.set_weights(torch.zeros(clone.num_weights))
        assert torch.allclose(net_8bit.get_weights(), w_orig)

    def test_clone_has_same_weights(self, net_8bit: FeedForwardNet):
        clone = net_8bit.clone()
        assert torch.allclose(net_8bit.get_weights(), clone.get_weights())

    def test_clone_same_output(self, net_8bit: FeedForwardNet):
        clone = net_8bit.clone()
        x = torch.randn(8, 8)
        assert torch.allclose(net_8bit(x), clone(x))


# ── Weight abs sum ─────────────────────────────────────────────────

class TestWeightAbsSum:
    def test_positive(self, net_8bit: FeedForwardNet):
        assert net_8bit.weight_abs_sum() > 0

    def test_zero_weights(self):
        net = FeedForwardNet([2, 2, 1])
        net.set_weights(torch.zeros(net.num_weights))
        assert net.weight_abs_sum() == 0.0

    def test_known_value(self):
        net = FeedForwardNet([2, 1])
        # 2 weights + 1 bias = 3 params
        net.set_weights(torch.tensor([-1.0, 2.0, -0.5]))
        assert math.isclose(net.weight_abs_sum(), 3.5, rel_tol=1e-6)


# ── Evaluate (MSE) ─────────────────────────────────────────────────

class TestEvaluate:
    def test_perfect_prediction(self):
        """MSE should be ~0 if output matches labels."""
        net = FeedForwardNet([2, 1])
        x = torch.tensor([[0.0, 0.0]])
        # Sigmoid output ≈ 0.5 when weights are small; set labels accordingly
        with torch.no_grad():
            pred = net(x)
        mse = net.evaluate(x, pred)
        assert mse < 1e-10

    def test_mse_nonnegative(self, net_8bit: FeedForwardNet, dummy_data):
        x, y = dummy_data
        assert net_8bit.evaluate(x, y) >= 0.0

    def test_mse_bounded(self, net_8bit: FeedForwardNet):
        """With sigmoid output [0,1] and labels in [0,1], MSE ≤ 1."""
        x = torch.randn(32, 8)
        y = torch.ones(32, 1)
        assert net_8bit.evaluate(x, y) <= 1.0


# ── SGD training ───────────────────────────────────────────────────

class TestTrainSGD:
    def test_returns_evaluation_count(self, net_8bit: FeedForwardNet, dummy_data):
        x, y = dummy_data
        evals = net_8bit.train_sgd(x, y, epochs=2, lr=0.01, batch_size=16)
        # Each epoch = 1 full dataset pass = 1 evaluation
        assert evals == 2

    def test_evaluation_count_partial_batch(self):
        net = FeedForwardNet([4, 4, 1])
        x = torch.randn(10, 4)
        y = torch.randn(10, 1)
        evals = net.train_sgd(x, y, epochs=1, lr=0.01, batch_size=8)
        # 1 epoch = 1 full dataset pass = 1 evaluation
        assert evals == 1

    def test_training_reduces_loss(self):
        """Training on a learnable pattern should reduce MSE."""
        torch.manual_seed(123)
        net = FeedForwardNet([4, 8, 8, 1])
        x = torch.randn(64, 4)
        y = (x.sum(dim=1, keepdim=True) > 0).float()
        loss_before = net.evaluate(x, y)
        net.train_sgd(x, y, epochs=50, lr=0.01, batch_size=32)
        loss_after = net.evaluate(x, y)
        assert loss_after < loss_before

    def test_weights_change_after_training(self, net_8bit: FeedForwardNet, dummy_data):
        x, y = dummy_data
        w_before = net_8bit.get_weights().clone()
        net_8bit.train_sgd(x, y, epochs=1, lr=0.01, batch_size=16)
        w_after = net_8bit.get_weights()
        assert not torch.allclose(w_before, w_after)
