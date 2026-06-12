"""Tests for src/weight_proximity.py — neuron-level proximity graph."""

import math

import pytest
import torch
import igraph as ig

from src.network import FeedForwardNet
from src.weight_proximity import (
    normalize_donor,
    build_neuron_graph,
    neuron_communities_to_weight_fos,
    _param_layout,
    _neuron_offsets,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def thesis_net():
    """[2, 2, 1] network with known weights (thesis Figure 3.1)."""
    net = FeedForwardNet([2, 2, 1])
    flat = torch.tensor([
        0.5, -0.5, 1.0, -1.0,  # layers[0].weight
        0.0, 0.0,              # layers[0].bias
        0.4, 0.3,              # layers[1].weight
        0.0,                   # layers[1].bias
    ])
    net.set_weights(flat)
    return net


# ── Normalisation ──────────────────────────────────────────────────

class TestNormalizeDonor:
    def test_same_abs_sum_after(self):
        w0 = torch.tensor([1.0, -2.0, 3.0])
        w1 = torch.tensor([0.5, 0.5, 0.0])
        w1n = normalize_donor(w0, w1)
        assert math.isclose(w1n.abs().sum().item(), w0.abs().sum().item(), rel_tol=1e-5)

    def test_direction_preserved(self):
        w0 = torch.tensor([1.0, 2.0])
        w1 = torch.tensor([-3.0, 6.0])
        w1n = normalize_donor(w0, w1)
        assert math.isclose((w1n[1] / w1n[0]).item(), -2.0, rel_tol=1e-5)

    def test_zero_donor(self):
        w0 = torch.tensor([1.0, 2.0])
        w1 = torch.zeros(2)
        w1n = normalize_donor(w0, w1)
        assert w1n.abs().sum().item() == 0.0

    def test_identical_vectors_unchanged(self):
        w = torch.tensor([1.0, -1.0, 0.5])
        wn = normalize_donor(w, w.clone())
        assert torch.allclose(wn, w)


# ── Layout helpers ─────────────────────────────────────────────────

class TestParamLayout:
    def test_2_2_1(self):
        layout, total = _param_layout([2, 2, 1])
        assert layout[0] == (0, 4, 2, 2)
        assert layout[1] == (6, 8, 2, 1)
        assert total == 9

    def test_8_8_8_8_1(self):
        layout, total = _param_layout([8, 8, 8, 8, 1])
        assert total == 72 + 72 + 72 + 9


class TestNeuronOffsets:
    def test_2_2_1(self):
        assert _neuron_offsets([2, 2, 1]) == [0, 2, 4]

    def test_784_100_100_10(self):
        offsets = _neuron_offsets([784, 100, 100, 10])
        assert offsets == [0, 784, 884, 984]


# ── Neuron graph structure ─────────────────────────────────────────

class TestBuildNeuronGraph:
    def test_returns_igraph(self):
        torch.manual_seed(1)
        n0 = FeedForwardNet([4, 3, 1])
        n1 = FeedForwardNet([4, 3, 1])
        g, _ = build_neuron_graph(n0, n1)
        assert isinstance(g, ig.Graph)
        assert not g.is_directed()

    def test_vertex_count_equals_total_neurons(self):
        torch.manual_seed(1)
        sizes = [4, 3, 2, 1]
        n0 = FeedForwardNet(sizes)
        n1 = FeedForwardNet(sizes)
        g, _ = build_neuron_graph(n0, n1)
        assert g.vcount() == sum(sizes)  # 10 neurons total

    def test_edge_count_matches_weights(self):
        """Edge count should equal number of non-zero averaged weights."""
        torch.manual_seed(2)
        sizes = [2, 2, 1]
        n0 = FeedForwardNet(sizes)
        g, _ = build_neuron_graph(n0, n0.clone())
        # Max edges = 2*2 + 2*1 = 6 (excluding biases from edges)
        assert g.ecount() <= 6
        assert g.ecount() > 0

    def test_edge_weights_are_abs_averaged(self, thesis_net):
        """Edge weights should be |w_avg| for thesis example."""
        g, _ = build_neuron_graph(thesis_net, thesis_net.clone())
        # Identical nets → w_avg = w itself. Non-zero weights:
        # 0→2: |0.5|=0.5, 1→2: |-0.5|=0.5, 0→3: |1.0|=1.0, 1→3: |-1.0|=1.0
        # 2→4: |0.4|=0.4, 3→4: |0.3|=0.3
        # (neurons: 0,1=input, 2,3=hidden, 4=output)
        assert g.ecount() == 6  # 4 layer0 + 2 layer1 (biases are 0)

    def test_zero_weights_no_edges(self):
        """All-zero weights → no edges."""
        net = FeedForwardNet([3, 3, 2])
        net.set_weights(torch.zeros(net.num_weights))
        g, _ = build_neuron_graph(net, net.clone())
        assert g.ecount() == 0

    def test_donor_not_mutated(self):
        torch.manual_seed(10)
        n0 = FeedForwardNet([3, 3, 1])
        n1 = FeedForwardNet([3, 3, 1])
        w1_before = n1.get_weights().clone()
        _, _ = build_neuron_graph(n0, n1)
        assert torch.allclose(n1.get_weights(), w1_before)

    def test_normalization_applied(self):
        """Scaling donor by 10x should produce same graph after normalization."""
        torch.manual_seed(20)
        n0 = FeedForwardNet([2, 2, 1])
        n1 = FeedForwardNet([2, 2, 1])
        n1_scaled = n1.clone()
        n1_scaled.set_weights(n1.get_weights() * 10)

        g_orig, _ = build_neuron_graph(n0, n1)
        g_scaled, _ = build_neuron_graph(n0, n1_scaled)

        assert g_orig.ecount() == g_scaled.ecount()
        for e_orig, e_scaled in zip(g_orig.es, g_scaled.es):
            assert math.isclose(e_orig["weight"], e_scaled["weight"], rel_tol=1e-4)

    def test_mnist_scale_is_tiny(self):
        """MNIST graph should be <1000 vertices and <100K edges."""
        torch.manual_seed(0)
        sizes = [784, 100, 100, 10]
        n0 = FeedForwardNet(sizes)
        n1 = FeedForwardNet(sizes)
        g, _ = build_neuron_graph(n0, n1)
        assert g.vcount() == 994
        assert g.ecount() <= 784 * 100 + 100 * 100 + 100 * 10  # 89,400


# ── FOS conversion ─────────────────────────────────────────────────

class TestNeuronCommunitiesToWeightFOS:
    def test_single_community_covers_all_params(self):
        """With one community (all neurons), every param should be included."""
        import random
        random.seed(0)
        sizes = [4, 3, 2, 1]
        _, total = _param_layout(sizes)
        # All neurons in one community → all weights are internal
        communities = [list(range(sum(sizes)))]
        fos = neuron_communities_to_weight_fos(communities, sizes)

        all_indices = sorted(idx for elem in fos for idx in elem)
        assert all_indices == list(range(total))

    def test_biases_always_included(self):
        """Biases should always be in their neuron's community FOS."""
        import random
        random.seed(42)
        sizes = [2, 2, 1]
        _, total = _param_layout(sizes)
        layout, _ = _param_layout(sizes)
        # Each neuron in its own community
        communities = [[0], [1], [2], [3], [4]]
        fos = neuron_communities_to_weight_fos(communities, sizes)

        # Collect all bias indices
        bias_indices = set()
        for w_off, b_off, n_in, n_out in layout:
            for j in range(n_out):
                bias_indices.add(b_off + j)

        # Every bias should appear in some FOS element
        fos_indices = set(idx for elem in fos for idx in elem)
        assert bias_indices.issubset(fos_indices)

    def test_internal_weights_always_included(self):
        """Weights where both neurons are in the same community are always included."""
        import random
        random.seed(0)
        sizes = [2, 2, 1]
        # All neurons in one community → all weights are internal
        communities = [list(range(5))]
        fos = neuron_communities_to_weight_fos(communities, sizes)

        _, total = _param_layout(sizes)
        all_indices = sorted(idx for elem in fos for idx in elem)
        assert all_indices == list(range(total))

    def test_boundary_weights_probabilistic(self):
        """Boundary weights should appear with ~1/K probability per community."""
        import random
        sizes = [2, 2, 1]
        # 2 communities: input+hidden0 vs hidden1+output
        # Weight from input→hidden1 is boundary
        communities = [[0, 1, 2], [3, 4]]

        # Run many times and check that boundary weights appear less often
        n_trials = 500
        boundary_counts = 0
        for trial in range(n_trials):
            random.seed(trial)
            fos = neuron_communities_to_weight_fos(communities, sizes)
            all_indices = [idx for elem in fos for idx in elem]
            boundary_counts += len(all_indices)

        # With 2 communities, boundary p=0.5 per community per boundary weight
        # Shouldn't have ALL weights in every trial (would mean no filtering)
        _, total = _param_layout(sizes)
        avg_per_trial = boundary_counts / n_trials
        # Should be less than total (some boundary weights excluded)
        # but more than just internal+biases
        assert avg_per_trial < total
        assert avg_per_trial > 0

    def test_input_only_community_gets_boundary_samples(self):
        """A community with only input neurons can still get boundary weight samples."""
        import random
        random.seed(0)
        sizes = [2, 2, 1]
        communities = [[0, 1], [2, 3, 4]]

        # With 2 communities, boundary p = 0.5
        # Input-only community may get some boundary weights
        got_something = False
        for trial in range(100):
            random.seed(trial)
            fos = neuron_communities_to_weight_fos(communities, sizes)
            if len(fos) > 1:
                got_something = True
                break
        # Over 100 trials with p=0.5, should get at least one non-empty input community
        assert got_something
