"""Tests for src/neuron_similarity.py — alignment methods."""

import pytest
import torch

from src.network import FeedForwardNet
from src.neuron_similarity import (
    neuron_similarity_rearrange,
    activation_similarity_rearrange,
    rebasin_rearrange,
)


# ── Helpers ──────────────────────────────────────────────────────────

def _permute_hidden_layer(net: FeedForwardNet, layer_idx: int, perm: list[int]) -> FeedForwardNet:
    """Manually permute neurons in a hidden layer.

    layer_idx: 1-based hidden layer index (matches layer_sizes).
    perm: perm[new_pos] = old_pos.
    """
    out = net.clone()
    idx = torch.tensor(perm, dtype=torch.long)
    li_in = layer_idx - 1
    li_out = layer_idx
    out.layers[li_in].weight.data = out.layers[li_in].weight.data[idx, :]
    if out.layers[li_in].bias is not None:
        out.layers[li_in].bias.data = out.layers[li_in].bias.data[idx]
    out.layers[li_out].weight.data = out.layers[li_out].weight.data[:, idx]
    return out


def _outputs_close(n1: FeedForwardNet, n2: FeedForwardNet, x: torch.Tensor, atol: float = 1e-5) -> bool:
    with torch.no_grad():
        return torch.allclose(n1(x), n2(x), atol=atol)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def inputs_small():
    torch.manual_seed(0)
    return torch.randn(32, 4)


@pytest.fixture
def inputs_8bit():
    """All 256 8-bit input patterns as floats."""
    rows = []
    for i in range(256):
        bits = [(i >> b) & 1 for b in range(8)]
        rows.append(bits)
    return torch.tensor(rows, dtype=torch.float32)


# ── Basic contract ──────────────────────────────────────────────────

class TestBasicContract:
    def test_returns_new_network(self):
        torch.manual_seed(1)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        result = neuron_similarity_rearrange(p0, p1)
        assert isinstance(result, FeedForwardNet)

    def test_does_not_modify_p1(self):
        torch.manual_seed(2)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        w1_before = p1.get_weights().clone()
        neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(p1.get_weights(), w1_before)

    def test_does_not_modify_p0(self):
        torch.manual_seed(3)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        w0_before = p0.get_weights().clone()
        neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(p0.get_weights(), w0_before)

    def test_same_architecture(self):
        torch.manual_seed(4)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        result = neuron_similarity_rearrange(p0, p1)
        assert result.layer_sizes == p0.layer_sizes


# ── Permutation recovery ────────────────────────────────────────────

class TestPermutationRecovery:
    def test_single_hidden_layer_swap(self, inputs_small):
        """Swap two neurons in a single hidden layer, should recover."""
        torch.manual_seed(10)
        p0 = FeedForwardNet([4, 3, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[1, 0, 2])

        assert _outputs_close(p0, p1, inputs_small)

        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_single_hidden_layer_full_reverse(self, inputs_small):
        """Fully reverse neuron order in a hidden layer."""
        torch.manual_seed(11)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[3, 2, 1, 0])
        assert _outputs_close(p0, p1, inputs_small)

        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_multi_hidden_layer_permutation(self, inputs_small):
        """Permute neurons independently in two hidden layers."""
        torch.manual_seed(12)
        p0 = FeedForwardNet([4, 3, 3, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[2, 0, 1])
        p1 = _permute_hidden_layer(p1, layer_idx=2, perm=[1, 2, 0])
        assert _outputs_close(p0, p1, inputs_small)

        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_identity_permutation_is_noop(self):
        """If p1 == p0, rearrangement should be identity."""
        torch.manual_seed(13)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = p0.clone()
        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)


# ── Functional equivalence ──────────────────────────────────────────

class TestFunctionalEquivalence:
    def test_rearranged_preserves_function(self, inputs_small):
        """Rearranging should not change the network's function."""
        torch.manual_seed(20)
        p0 = FeedForwardNet([4, 4, 4, 1])
        p1 = FeedForwardNet([4, 4, 4, 1])
        result = neuron_similarity_rearrange(p0, p1)
        assert _outputs_close(p1, result, inputs_small)

    def test_rearranged_preserves_function_8bit(self, inputs_8bit):
        """Larger test on 8-bit architecture."""
        torch.manual_seed(21)
        p0 = FeedForwardNet([8, 8, 8, 8, 1])
        p1 = FeedForwardNet([8, 8, 8, 8, 1])
        result = neuron_similarity_rearrange(p0, p1)
        assert _outputs_close(p1, result, inputs_8bit)

    def test_permuted_then_rearranged_same_function(self, inputs_small):
        """Permute + rearrange should still be functionally identical."""
        torch.manual_seed(22)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[3, 1, 0, 2])
        result = neuron_similarity_rearrange(p0, p1)
        assert _outputs_close(p0, result, inputs_small)
        assert _outputs_close(p1, result, inputs_small)


# ── Matching quality ─────────────────────────────────────────────────

class TestMatchingQuality:
    def test_reduces_weight_distance(self, inputs_small):
        """After alignment, weight distance to p0 should decrease for permuted p1."""
        torch.manual_seed(30)
        p0 = FeedForwardNet([4, 4, 4, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[3, 2, 1, 0])
        p1 = _permute_hidden_layer(p1, layer_idx=2, perm=[2, 0, 3, 1])

        dist_before = (p0.get_weights() - p1.get_weights()).abs().sum().item()
        result = neuron_similarity_rearrange(p0, p1)
        dist_after = (p0.get_weights() - result.get_weights()).abs().sum().item()

        assert dist_after < dist_before


# ── Edge cases ──────────────────────────────────────────────────────

class TestEdgeCases:
    def test_single_neuron_hidden_layer(self):
        """With 1 neuron per hidden layer, there's nothing to permute."""
        torch.manual_seed(40)
        p0 = FeedForwardNet([3, 1, 1, 1])
        p1 = FeedForwardNet([3, 1, 1, 1])
        w1_before = p1.get_weights().clone()
        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), w1_before, atol=1e-6)

    def test_two_neuron_hidden_layer(self, inputs_small):
        """Simplest non-trivial case: 2 neurons, swap or not."""
        torch.manual_seed(41)
        p0 = FeedForwardNet([2, 2, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[1, 0])
        result = neuron_similarity_rearrange(p0, p1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)


# ── Activation-based neuron similarity (thesis Algorithm 3.4) ────────

class TestActivationSimilarityBasicContract:
    def test_returns_new_network(self, inputs_small):
        torch.manual_seed(1)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert isinstance(result, FeedForwardNet)

    def test_does_not_modify_inputs(self, inputs_small):
        torch.manual_seed(2)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        w0_before = p0.get_weights().clone()
        w1_before = p1.get_weights().clone()
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        activation_similarity_rearrange(p0, p1, a0, a1)
        assert torch.allclose(p0.get_weights(), w0_before)
        assert torch.allclose(p1.get_weights(), w1_before)

    def test_same_architecture(self, inputs_small):
        torch.manual_seed(3)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = FeedForwardNet([4, 3, 2, 1])
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert result.layer_sizes == p0.layer_sizes


class TestActivationSimilarityPermutationRecovery:
    def test_single_hidden_layer_swap(self, inputs_small):
        """Swap two neurons — activation similarity should recover."""
        torch.manual_seed(10)
        p0 = FeedForwardNet([4, 3, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[1, 0, 2])
        assert _outputs_close(p0, p1, inputs_small)

        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_single_hidden_layer_full_reverse(self, inputs_small):
        """Fully reverse neuron order."""
        torch.manual_seed(11)
        p0 = FeedForwardNet([4, 4, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[3, 2, 1, 0])
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_multi_hidden_layer_permutation(self, inputs_small):
        """Permute neurons independently in two hidden layers."""
        torch.manual_seed(12)
        p0 = FeedForwardNet([4, 3, 3, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[2, 0, 1])
        p1 = _permute_hidden_layer(p1, layer_idx=2, perm=[1, 2, 0])
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)

    def test_identity_is_noop(self, inputs_small):
        """If p1 == p0, result should match p0."""
        torch.manual_seed(13)
        p0 = FeedForwardNet([4, 3, 2, 1])
        p1 = p0.clone()
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert torch.allclose(result.get_weights(), p0.get_weights(), atol=1e-5)


class TestActivationSimilarityFunctionalEquivalence:
    def test_preserves_function(self, inputs_small):
        """Rearranging should not change the network's function."""
        torch.manual_seed(20)
        p0 = FeedForwardNet([4, 4, 4, 1])
        p1 = FeedForwardNet([4, 4, 4, 1])
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert _outputs_close(p1, result, inputs_small)

    def test_preserves_function_8bit(self, inputs_8bit):
        """Larger test on 8-bit architecture."""
        torch.manual_seed(21)
        p0 = FeedForwardNet([8, 8, 8, 8, 1])
        p1 = FeedForwardNet([8, 8, 8, 8, 1])
        a0 = p0.get_activation_values(inputs_8bit)
        a1 = p1.get_activation_values(inputs_8bit)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        assert _outputs_close(p1, result, inputs_8bit)


class TestActivationSimilarityMatchingQuality:
    def test_reduces_weight_distance(self, inputs_small):
        """After alignment, weight distance should decrease for permuted p1."""
        torch.manual_seed(30)
        p0 = FeedForwardNet([4, 4, 4, 1])
        p1 = _permute_hidden_layer(p0, layer_idx=1, perm=[3, 2, 1, 0])
        p1 = _permute_hidden_layer(p1, layer_idx=2, perm=[2, 0, 3, 1])

        dist_before = (p0.get_weights() - p1.get_weights()).abs().sum().item()
        a0 = p0.get_activation_values(inputs_small)
        a1 = p1.get_activation_values(inputs_small)
        result = activation_similarity_rearrange(p0, p1, a0, a1)
        dist_after = (p0.get_weights() - result.get_weights()).abs().sum().item()
        assert dist_after < dist_before
