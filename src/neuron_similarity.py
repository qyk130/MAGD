"""Neuron alignment for crossover.

Two alignment strategies:

1. **Activation-based greedy matching** (thesis Algorithm 3.4):
   For each hidden layer, computes pairwise L1 distance of activation
   vectors, then greedily assigns each donor neuron to the closest
   available parent neuron.  Requires a forward pass on reference data.

2. **Git Re-Basin weight matching** (Ainsworth et al. 2023):
   For each hidden layer, computes a cost matrix from weight inner
   products, solves the optimal assignment via the Hungarian algorithm.
   Data-free, globally optimal, O(n^3) per layer.

Both methods process layers sequentially so that permutations from
layer l are reflected in the weights read by layer l+1.
"""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment

from src.network import FeedForwardNet


# ------------------------------------------------------------------
# Helper: apply a permutation to a hidden layer of a network
# ------------------------------------------------------------------

def _apply_permutation(
    net: FeedForwardNet,
    layer_idx: int,
    perm: torch.Tensor,
) -> None:
    """Permute neurons in hidden layer *layer_idx* (1-based) in-place.

    Rearranges both the incoming weights/bias (rows of layers[li_in])
    and the outgoing weights (columns of layers[li_out]).
    """
    li_in = layer_idx - 1
    li_out = layer_idx
    net.layers[li_in].weight.data = net.layers[li_in].weight.data[perm, :]
    if net.layers[li_in].bias is not None:
        net.layers[li_in].bias.data = net.layers[li_in].bias.data[perm]
    net.layers[li_out].weight.data = net.layers[li_out].weight.data[:, perm]


# ------------------------------------------------------------------
# 1. Activation-based greedy matching (thesis Algorithm 3.4)
# ------------------------------------------------------------------

def activation_similarity_rearrange(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
    p0_activations: dict[int, torch.Tensor],
    p1_activations: dict[int, torch.Tensor],
) -> FeedForwardNet:
    """Rearrange *p1*'s hidden neurons to align with *p0* using activation signs.

    For each hidden layer, computes Hamming distance of activation sign
    patterns and solves optimal assignment via the Hungarian algorithm.

    Accepts both full activation tensors (float) and sign tensors (bool)
    from get_activation_signs().  With bool inputs, memory is O(batch*M)
    in int8 instead of float32 and the distance matrix is computed via a
    single (M, M) matmul — no O(batch*M*M) intermediate tensor.

    Parameters
    ----------
    p0 : parent network (reference).
    p1 : donor network (will be rearranged).
    p0_activations : {layer_idx: (batch, N_l)} from get_activation_signs()
                     or get_activation_values().
    p1_activations : {layer_idx: (batch, N_l)} likewise.

    Returns
    -------
    A new FeedForwardNet with p1's hidden neurons permuted to align with p0.
    """
    assert p0.layer_sizes == p1.layer_sizes
    p1_out = p1.clone()

    n_hidden = len(p0.layer_sizes) - 2
    device = next(p0.parameters()).device

    for l in range(1, n_hidden + 1):
        a0 = p0_activations[l]  # (batch, M), bool or float
        a1 = p1_activations[l]  # (batch, M)
        M = a0.shape[1]

        # Convert to bool signs if given full activations
        s0 = (a0 > 0) if a0.dtype != torch.bool else a0  # (batch, M)
        s1 = (a1 > 0) if a1.dtype != torch.bool else a1

        # Hamming distance via matmul — O(M^2 * batch) but no (batch,M,M)
        # intermediate: ham[i,j] = n0[i] + n1[j] - 2 * (s0.T @ s1)[i,j]
        s0f = s0.float()  # (batch, M)
        s1f = s1.float()
        n0 = s0f.sum(dim=0)  # (M,)
        n1 = s1f.sum(dim=0)  # (M,)
        overlap = s0f.t() @ s1f  # (M, M) — number of samples both active
        dist = n0.unsqueeze(1) + n1.unsqueeze(0) - 2 * overlap  # (M, M)

        # Optimal assignment via Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(dist.numpy())
        perm = torch.tensor(col_ind, dtype=torch.long, device=device)

        _apply_permutation(p1_out, l, perm)

    return p1_out


# ------------------------------------------------------------------
# 2. Git Re-Basin weight matching (Ainsworth et al. 2023)
# ------------------------------------------------------------------

def rebasin_rearrange(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
) -> FeedForwardNet:
    """Rearrange *p1*'s hidden neurons to align with *p0* via weight matching.

    For each hidden layer, computes a cost matrix from the inner product
    of incoming weight vectors (including bias), solves the optimal
    assignment via the Hungarian algorithm.

    Parameters
    ----------
    p0 : parent network (reference for matching).
    p1 : donor network (will be rearranged).

    Returns
    -------
    A new FeedForwardNet with p1's hidden neurons permuted to align with p0.
    """
    assert p0.layer_sizes == p1.layer_sizes
    p1_out = p1.clone()

    n_hidden = len(p0.layer_sizes) - 2  # number of hidden layers

    device = next(p0.parameters()).device

    for l in range(1, n_hidden + 1):
        li_in = l - 1   # linear layer index feeding into hidden layer l
        li_out = l       # linear layer index reading from hidden layer l

        # Incoming weight vectors on CPU (avoids CUDA host-pinned allocation
        # for tiny matmul that goes straight to scipy anyway)
        w0 = p0.layers[li_in].weight.data.cpu()       # (M, K)
        w1 = p1_out.layers[li_in].weight.data.cpu()   # (M, K)

        # Include bias for a more complete similarity signal
        if p0.layers[li_in].bias is not None:
            b0 = p0.layers[li_in].bias.data.cpu().unsqueeze(1)   # (M, 1)
            b1 = p1_out.layers[li_in].bias.data.cpu().unsqueeze(1)
            w0 = torch.cat([w0, b0], dim=1)   # (M, K+1)
            w1 = torch.cat([w1, b1], dim=1)

        # Cost matrix: negative inner product (minimize cost = maximize similarity)
        # C[i, j] = -w0[i] · w1[j]
        cost = -(w0 @ w1.t())   # (M, M) — CPU, tiny

        # Solve optimal assignment via Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost.float().numpy())
        # col_ind[i] = j  means: position i in aligned p1 should get p1's neuron j
        perm = torch.tensor(col_ind, dtype=torch.long, device=device)

        _apply_permutation(p1_out, l, perm)

    return p1_out


# ------------------------------------------------------------------
# 3. Per-layer magnitude normalization (before crossover)
# ------------------------------------------------------------------

def layer_normalize(p0: FeedForwardNet, p1: FeedForwardNet) -> FeedForwardNet:
    """Return a copy of p1 with each layer's weights scaled to match p0's layer norms.

    For each linear layer, the L2 norm of p1's weight matrix is rescaled to
    equal that of p0's.  Biases are scaled by the same factor.  This removes
    magnitude asymmetry between individuals before crossover without changing
    the network's function (up to numerical precision through ReLU).

    Parameters
    ----------
    p0 : reference network (magnitudes are preserved).
    p1 : donor network (will be rescaled, in a fresh copy).

    Returns
    -------
    A new FeedForwardNet with p1's layer magnitudes matched to p0's.
    """
    p1_out = p1.clone()
    for layer0, layer1 in zip(p0.layers, p1_out.layers):
        norm0 = layer0.weight.data.norm()
        norm1 = layer1.weight.data.norm()
        if norm1 > 1e-12:
            scale = norm0 / norm1
            layer1.weight.data.mul_(scale)
            if layer1.bias is not None:
                layer1.bias.data.mul_(scale)
    return p1_out


# ------------------------------------------------------------------
# Backwards-compatible alias (used by existing code)
# ------------------------------------------------------------------

def neuron_similarity_rearrange(
    p0: FeedForwardNet,
    p1: FeedForwardNet,
) -> FeedForwardNet:
    """Alias for rebasin_rearrange (backwards compatibility)."""
    return rebasin_rearrange(p0, p1)
