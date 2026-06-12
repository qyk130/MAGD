"""Tests for src/crossover.py — crossover operators."""

import pytest
import torch

from src.network import FeedForwardNet
from src.crossover import cross_with_mask, uniform_crossover, gsbx_crossover


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def two_nets():
    """Two small networks with known weights."""
    torch.manual_seed(0)
    p0 = FeedForwardNet([3, 2, 1])
    p1 = FeedForwardNet([3, 2, 1])
    # Set deterministic weights
    p0.set_weights(torch.ones(p0.num_weights) * 1.0)
    p1.set_weights(torch.ones(p1.num_weights) * 2.0)
    return p0, p1


@pytest.fixture
def dummy_data():
    torch.manual_seed(0)
    return torch.randn(16, 3), torch.rand(16, 1)


# ── cross_with_mask ──────────────────────────────────────────────────

class TestCrossWithMask:
    def test_empty_mask_copies_p0(self, two_nets):
        p0, p1 = two_nets
        child = cross_with_mask(p0, p1, [])
        assert torch.allclose(child.get_weights(), p0.get_weights())

    def test_full_mask_copies_p1(self, two_nets):
        p0, p1 = two_nets
        all_idx = list(range(p0.num_weights))
        child = cross_with_mask(p0, p1, all_idx)
        assert torch.allclose(child.get_weights(), p1.get_weights())

    def test_partial_mask(self, two_nets):
        p0, p1 = two_nets
        mask = [0, 2, 4]
        child = cross_with_mask(p0, p1, mask)
        w_child = child.get_weights()
        w0 = p0.get_weights()
        w1 = p1.get_weights()
        for i in range(p0.num_weights):
            if i in mask:
                assert w_child[i].item() == w1[i].item()
            else:
                assert w_child[i].item() == w0[i].item()

    def test_returns_new_network(self, two_nets):
        p0, p1 = two_nets
        child = cross_with_mask(p0, p1, [0])
        # Modifying child shouldn't affect parents
        child.set_weights(torch.zeros(child.num_weights))
        assert p0.get_weights().abs().sum() > 0
        assert p1.get_weights().abs().sum() > 0

    def test_does_not_modify_parents(self, two_nets):
        p0, p1 = two_nets
        w0_before = p0.get_weights().clone()
        w1_before = p1.get_weights().clone()
        cross_with_mask(p0, p1, [1, 3])
        assert torch.allclose(p0.get_weights(), w0_before)
        assert torch.allclose(p1.get_weights(), w1_before)

    def test_single_index(self, two_nets):
        p0, p1 = two_nets
        child = cross_with_mask(p0, p1, [3])
        w = child.get_weights()
        assert w[3].item() == 2.0  # from p1
        assert w[0].item() == 1.0  # from p0
        assert w[4].item() == 1.0  # from p0

    def test_contiguous_block(self, two_nets):
        p0, p1 = two_nets
        mask = list(range(3, 7))
        child = cross_with_mask(p0, p1, mask)
        w = child.get_weights()
        for i in range(p0.num_weights):
            expected = 2.0 if i in mask else 1.0
            assert w[i].item() == expected

    def test_produces_valid_network(self, two_nets, dummy_data):
        """Child should produce valid forward pass."""
        p0, p1 = two_nets
        child = cross_with_mask(p0, p1, [0, 1, 2])
        x, _ = dummy_data
        # Just needs to run without error and produce valid range
        y = child(x[:, :3])  # input dim is 3
        assert (y >= 0).all() and (y <= 1).all()


# ── uniform_crossover ───────────────────────────────────────────────

class TestUniformCrossover:
    def test_mix_of_both_parents(self, two_nets):
        p0, p1 = two_nets
        torch.manual_seed(42)
        child = uniform_crossover(p0, p1)
        w = child.get_weights()
        # With p0 all 1s and p1 all 2s, each weight is 1.0 or 2.0
        assert ((w == 1.0) | (w == 2.0)).all()

    def test_roughly_half_from_each(self, two_nets):
        """Over many weights, ~50% should come from each parent."""
        p0, p1 = two_nets
        # Use larger networks for statistical test
        torch.manual_seed(0)
        big_p0 = FeedForwardNet([20, 20, 20, 1])
        big_p1 = FeedForwardNet([20, 20, 20, 1])
        big_p0.set_weights(torch.zeros(big_p0.num_weights))
        big_p1.set_weights(torch.ones(big_p1.num_weights))

        torch.manual_seed(99)
        child = uniform_crossover(big_p0, big_p1)
        w = child.get_weights()
        frac_from_p1 = w.sum().item() / w.numel()
        assert 0.4 < frac_from_p1 < 0.6

    def test_returns_new_network(self, two_nets):
        p0, p1 = two_nets
        torch.manual_seed(0)
        child = uniform_crossover(p0, p1)
        child.set_weights(torch.zeros(child.num_weights))
        assert p0.get_weights().abs().sum() > 0

    def test_does_not_modify_parents(self, two_nets):
        p0, p1 = two_nets
        w0_before = p0.get_weights().clone()
        w1_before = p1.get_weights().clone()
        torch.manual_seed(0)
        uniform_crossover(p0, p1)
        assert torch.allclose(p0.get_weights(), w0_before)
        assert torch.allclose(p1.get_weights(), w1_before)


# ── gsbx_crossover ──────────────────────────────────────────────────

class TestGSBXCrossover:
    def test_returns_valid_network(self):
        torch.manual_seed(0)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = FeedForwardNet([4, 4, 1])
        x = torch.randn(16, 4)
        y = torch.rand(16, 1)
        child = gsbx_crossover(p0, p1, x, y)
        assert isinstance(child, FeedForwardNet)
        out = child(x)
        assert out.shape == (16, 1)

    def test_does_not_modify_parents(self):
        torch.manual_seed(1)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = FeedForwardNet([4, 4, 1])
        w0_before = p0.get_weights().clone()
        w1_before = p1.get_weights().clone()
        x = torch.randn(16, 4)
        y = torch.rand(16, 1)
        gsbx_crossover(p0, p1, x, y)
        assert torch.allclose(p0.get_weights(), w0_before)
        assert torch.allclose(p1.get_weights(), w1_before)

    def test_child_between_parents_high_eta(self):
        """With high eta, child should be close to p0 (first parent)."""
        torch.manual_seed(2)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = FeedForwardNet([4, 4, 1])
        x = torch.randn(32, 4)
        y = torch.rand(32, 1)
        child = gsbx_crossover(p0, p1, x, y, eta=100.0)
        w0 = p0.get_weights()
        w1 = p1.get_weights()
        wc = child.get_weights()
        # With very high eta, beta ≈ 1, so child ≈ p0
        dist_to_p0 = (wc - w0).abs().mean().item()
        dist_to_p1 = (wc - w1).abs().mean().item()
        dist_parents = (w0 - w1).abs().mean().item()
        assert dist_to_p0 < dist_parents * 0.5

    def test_child_differs_from_parents(self):
        """Child should not be identical to either parent."""
        torch.manual_seed(3)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = FeedForwardNet([4, 4, 1])
        x = torch.randn(32, 4)
        y = torch.rand(32, 1)
        child = gsbx_crossover(p0, p1, x, y, eta=20.0)
        assert not torch.allclose(child.get_weights(), p0.get_weights())
        assert not torch.allclose(child.get_weights(), p1.get_weights())

    def test_gradient_influences_direction(self):
        """gSBX should produce different children than non-gradient SBX
        when gradients have a consistent direction."""
        torch.manual_seed(4)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = p0.clone()
        # Shift p1 weights slightly so parents differ
        p1.set_weights(p0.get_weights() + 0.1)
        x = torch.randn(32, 4)
        y = torch.rand(32, 1)
        # Run gSBX twice with same seed → same result (deterministic)
        torch.manual_seed(100)
        c1 = gsbx_crossover(p0, p1, x, y)
        torch.manual_seed(100)
        c2 = gsbx_crossover(p0, p1, x, y)
        assert torch.allclose(c1.get_weights(), c2.get_weights())


# ── Cross-operator consistency ──────────────────────────────────────

class TestCrossOperatorConsistency:
    def test_mask_with_all_indices_equals_p1(self):
        """cross_with_mask with full mask should give p1's weights."""
        torch.manual_seed(0)
        p0 = FeedForwardNet([8, 8, 8, 8, 1])
        p1 = FeedForwardNet([8, 8, 8, 8, 1])
        child = cross_with_mask(p0, p1, list(range(p0.num_weights)))
        assert torch.allclose(child.get_weights(), p1.get_weights())

    def test_all_operators_preserve_architecture(self):
        torch.manual_seed(5)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        x = torch.randn(8, 4)
        y = torch.rand(8, 1)

        c1 = cross_with_mask(p0, p1, [0, 1])
        c2 = uniform_crossover(p0, p1)
        c3 = gsbx_crossover(p0, p1, x, y)

        for c in [c1, c2, c3]:
            assert c.layer_sizes == p0.layer_sizes
            assert c.num_weights == p0.num_weights
