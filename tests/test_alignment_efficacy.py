"""Efficacy tests for neuron alignment methods (rebasin / neuron_similarity).

These tests verify that alignment actually *helps* the EA — reducing
crossover damage, improving ROEM outcomes — not just that it produces
correct permutations (that's in test_neuron_similarity.py).

Both methods are tested:
  - "rebasin": Git Re-Basin weight matching (data-free, optimal)
  - "neuron_similarity": activation-based greedy matching (thesis Alg 3.4)
"""

import pytest
import random
import torch

from src.network import FeedForwardNet
from src.neuron_similarity import (
    activation_similarity_rearrange,
    rebasin_rearrange,
)
from src.crossover import cross_with_mask
from src.weight_proximity import build_neuron_graph
from src.community_detection import build_fos_from_neuron_graph
from src.roem import roem, ROEMConfig


# ── Helpers ──────────────────────────────────────────────────────────

def _permute_hidden_layer(net: FeedForwardNet, layer_idx: int, perm: list[int]) -> FeedForwardNet:
    """Manually permute neurons in a hidden layer (same as test_neuron_similarity)."""
    out = net.clone()
    idx = torch.tensor(perm, dtype=torch.long)
    li_in = layer_idx - 1
    li_out = layer_idx
    out.layers[li_in].weight.data = out.layers[li_in].weight.data[idx, :]
    if out.layers[li_in].bias is not None:
        out.layers[li_in].bias.data = out.layers[li_in].bias.data[idx]
    out.layers[li_out].weight.data = out.layers[li_out].weight.data[:, idx]
    return out


def _train_to_fit(net: FeedForwardNet, x: torch.Tensor, y: torch.Tensor,
                  epochs: int = 50, lr: float = 0.05) -> float:
    """Train a network and return its final MSE."""
    net.train_sgd(x, y, epochs=epochs, lr=lr, batch_size=min(32, x.size(0)))
    return net.evaluate(x, y)


def _align(method: str, p0: FeedForwardNet, p1: FeedForwardNet,
           x: torch.Tensor) -> FeedForwardNet:
    """Dispatch to the correct alignment function."""
    if method == "rebasin":
        return rebasin_rearrange(p0, p1)
    elif method == "neuron_similarity":
        a0 = p0.get_activation_values(x)
        a1 = p1.get_activation_values(x)
        return activation_similarity_rearrange(p0, p1, a0, a1)
    else:
        raise ValueError(f"Unknown method: {method}")


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def easy_data():
    """Linearly separable 4-dim data."""
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x.sum(dim=1, keepdim=True) > 0).float()
    return x, y


@pytest.fixture
def trained_pair(easy_data):
    """Two networks independently trained on the same data."""
    x, y = easy_data
    torch.manual_seed(10)
    net_a = FeedForwardNet([4, 6, 6, 1])
    _train_to_fit(net_a, x, y, epochs=80)

    torch.manual_seed(20)
    net_b = FeedForwardNet([4, 6, 6, 1])
    _train_to_fit(net_b, x, y, epochs=80)

    return net_a, net_b, x, y


METHODS = ["rebasin", "neuron_similarity"]


# ── Test 1: Permuted-copy crossover ──────────────────────────────────
# A permuted copy is functionally identical. With alignment, crossover
# between the original and the aligned permuted copy should be nearly
# non-destructive. Without alignment, it's very destructive.

class TestPermutedCopyCrossover:
    @pytest.mark.parametrize("method", METHODS)
    def test_alignment_prevents_crossover_damage_on_permuted_copy(self, easy_data, method):
        """Crossover with aligned permuted copy should preserve fitness."""
        x, y = easy_data
        torch.manual_seed(42)
        random.seed(42)
        parent = FeedForwardNet([4, 6, 6, 1])
        _train_to_fit(parent, x, y, epochs=100)
        parent_mse = parent.evaluate(x, y)

        # Create a permuted copy (functionally identical)
        permuted = _permute_hidden_layer(parent, layer_idx=1, perm=[3, 5, 1, 0, 4, 2])
        permuted = _permute_hidden_layer(permuted, layer_idx=2, perm=[4, 2, 0, 5, 1, 3])

        # Build FOS from parent + unaligned donor
        graph_raw, _ = build_neuron_graph(parent, permuted)
        fos_raw, _ = build_fos_from_neuron_graph(graph_raw, parent.layer_sizes)

        # Crossover WITHOUT alignment: uses mismatched neuron positions
        raw_mses = []
        for fi in fos_raw:
            offspring = cross_with_mask(parent, permuted, fi)
            raw_mses.append(offspring.evaluate(x, y))

        # Align, then crossover
        aligned = _align(method, parent, permuted, x)
        graph_aligned, _ = build_neuron_graph(parent, aligned)
        fos_aligned, _ = build_fos_from_neuron_graph(graph_aligned, parent.layer_sizes)

        aligned_mses = []
        for fi in fos_aligned:
            offspring = cross_with_mask(parent, aligned, fi)
            aligned_mses.append(offspring.evaluate(x, y))

        avg_raw = sum(raw_mses) / len(raw_mses)
        avg_aligned = sum(aligned_mses) / len(aligned_mses)

        # With alignment, offspring should be close to parent (nearly no damage)
        # Without alignment, offspring should be much worse
        assert avg_aligned < avg_raw, (
            f"[{method}] Aligned crossover should be less destructive: "
            f"aligned_avg={avg_aligned:.4f} vs raw_avg={avg_raw:.4f}"
        )
        # Aligned offspring should be close to parent fitness
        assert avg_aligned < parent_mse * 3.0, (
            f"[{method}] Aligned crossover on permuted copy should be near-lossless: "
            f"avg={avg_aligned:.4f} vs parent={parent_mse:.4f}"
        )


# ── Test 2: Independently trained networks ───────────────────────────
# Two independently trained networks have arbitrarily permuted hidden
# neurons. Alignment should reduce crossover damage.

class TestIndependentNetworkCrossover:
    def test_rebasin_reduces_crossover_damage(self, trained_pair):
        """Rebasin (optimal) should reduce crossover damage on independent nets."""
        net_a, net_b, x, y = trained_pair
        random.seed(42)

        # Without alignment
        graph_raw, _ = build_neuron_graph(net_a, net_b)
        fos_raw, _ = build_fos_from_neuron_graph(graph_raw, net_a.layer_sizes)
        raw_mses = []
        for fi in fos_raw:
            offspring = cross_with_mask(net_a, net_b, fi)
            raw_mses.append(offspring.evaluate(x, y))

        # With rebasin alignment
        random.seed(42)
        aligned_b = _align("rebasin", net_a, net_b, x)
        graph_aligned, _ = build_neuron_graph(net_a, aligned_b)
        fos_aligned, _ = build_fos_from_neuron_graph(graph_aligned, net_a.layer_sizes)
        aligned_mses = []
        for fi in fos_aligned:
            offspring = cross_with_mask(net_a, aligned_b, fi)
            aligned_mses.append(offspring.evaluate(x, y))

        avg_raw = sum(raw_mses) / len(raw_mses)
        avg_aligned = sum(aligned_mses) / len(aligned_mses)

        assert avg_aligned < avg_raw, (
            f"[rebasin] Aligned crossover should be less destructive: "
            f"aligned_avg={avg_aligned:.4f} vs raw_avg={avg_raw:.4f}"
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_alignment_reduces_weight_distance(self, trained_pair, method):
        """After alignment, donor weight vector should be closer to parent."""
        net_a, net_b, x, y = trained_pair

        dist_before = (net_a.get_weights() - net_b.get_weights()).norm().item()
        aligned_b = _align(method, net_a, net_b, x)
        dist_after = (net_a.get_weights() - aligned_b.get_weights()).norm().item()

        assert dist_after < dist_before, (
            f"[{method}] Alignment should reduce weight distance: "
            f"before={dist_before:.4f}, after={dist_after:.4f}"
        )


# ── Test 3: ROEM with alignment ─────────────────────────────────────
# Full ROEM pipeline: alignment should lead to better recovery rate
# and offspring fitness compared to no alignment.

class TestROEMWithAlignment:
    @pytest.mark.parametrize("method", METHODS)
    def test_roem_recovery_improves_with_alignment(self, trained_pair, method):
        """ROEM recovery rate should be higher with alignment."""
        net_a, net_b, x, y = trained_pair
        roem_cfg = ROEMConfig(
            rollout_epochs=3,
            rollout_lr=0.1,
            finetune_epochs=5,
            finetune_lr=0.01,
            batch_size=32,
        )

        # Without alignment
        torch.manual_seed(100)
        random.seed(100)
        graph_raw, _ = build_neuron_graph(net_a, net_b)
        fos_raw, _ = build_fos_from_neuron_graph(graph_raw, net_a.layer_sizes)
        r_raw = roem(net_a, net_b, fos_raw, x, y, roem_cfg)

        # With alignment
        torch.manual_seed(100)
        random.seed(100)
        aligned_b = _align(method, net_a, net_b, x)
        graph_aligned, _ = build_neuron_graph(net_a, aligned_b)
        fos_aligned, _ = build_fos_from_neuron_graph(graph_aligned, net_a.layer_sizes)
        r_aligned = roem(net_a, aligned_b, fos_aligned, x, y, roem_cfg)

        # Aligned ROEM should recover more FOS elements
        assert r_aligned.n_improved >= r_raw.n_improved, (
            f"[{method}] Aligned ROEM should have more recoveries: "
            f"aligned={r_aligned.n_improved}/{r_aligned.n_fos_tried} "
            f"vs raw={r_raw.n_improved}/{r_raw.n_fos_tried}"
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_roem_offspring_better_with_alignment(self, trained_pair, method):
        """ROEM offspring should have better fitness with alignment."""
        net_a, net_b, x, y = trained_pair
        roem_cfg = ROEMConfig(
            rollout_epochs=5,
            rollout_lr=0.1,
            finetune_epochs=10,
            finetune_lr=0.01,
            batch_size=32,
        )

        # Without alignment
        torch.manual_seed(200)
        random.seed(200)
        graph_raw, _ = build_neuron_graph(net_a, net_b)
        fos_raw, _ = build_fos_from_neuron_graph(graph_raw, net_a.layer_sizes)
        r_raw = roem(net_a, net_b, fos_raw, x, y, roem_cfg)

        # With alignment
        torch.manual_seed(200)
        random.seed(200)
        aligned_b = _align(method, net_a, net_b, x)
        graph_aligned, _ = build_neuron_graph(net_a, aligned_b)
        fos_aligned, _ = build_fos_from_neuron_graph(graph_aligned, net_a.layer_sizes)
        r_aligned = roem(net_a, aligned_b, fos_aligned, x, y, roem_cfg)

        raw_mse = r_raw.offspring.evaluate(x, y)
        aligned_mse = r_aligned.offspring.evaluate(x, y)

        # Aligned ROEM offspring should be at least as good
        assert aligned_mse <= raw_mse * 1.1, (
            f"[{method}] Aligned ROEM should not be worse: "
            f"aligned_mse={aligned_mse:.4f} vs raw_mse={raw_mse:.4f}"
        )


# ── Test 4: Best-of-FOS fitness after rollout ────────────────────────
# The key metric for alignment: after crossover + rollout, the best FOS
# element's fitness should be closer to the parent's original fitness.

class TestRolloutRecovery:
    @pytest.mark.parametrize("method", METHODS)
    def test_rollout_recovers_better_with_alignment(self, trained_pair, method):
        """Best post-rollout fitness should be better with alignment."""
        net_a, net_b, x, y = trained_pair
        roem_cfg = ROEMConfig(
            rollout_epochs=3,
            rollout_lr=0.1,
            finetune_epochs=1,  # minimal finetune — focus on rollout phase
            finetune_lr=0.01,
            batch_size=32,
        )
        parent_mse = net_a.evaluate(x, y)

        # Without alignment
        torch.manual_seed(300)
        random.seed(300)
        graph_raw, _ = build_neuron_graph(net_a, net_b)
        fos_raw, _ = build_fos_from_neuron_graph(graph_raw, net_a.layer_sizes)
        r_raw = roem(net_a, net_b, fos_raw, x, y, roem_cfg)

        # With alignment
        torch.manual_seed(300)
        random.seed(300)
        aligned_b = _align(method, net_a, net_b, x)
        graph_aligned, _ = build_neuron_graph(net_a, aligned_b)
        fos_aligned, _ = build_fos_from_neuron_graph(graph_aligned, net_a.layer_sizes)
        r_aligned = roem(net_a, aligned_b, fos_aligned, x, y, roem_cfg)

        # rollout_fitness is the best MSE after Phase 1 (crossover + rollout)
        # Lower is better — alignment should help rollout recover
        assert r_aligned.rollout_fitness <= r_raw.rollout_fitness * 1.1, (
            f"[{method}] Aligned rollout should recover better: "
            f"aligned={r_aligned.rollout_fitness:.4f} vs raw={r_raw.rollout_fitness:.4f} "
            f"(parent={parent_mse:.4f})"
        )
