"""Neuron-level proximity graph for FOS construction.

Builds a graph where **neurons are vertices** and **weight connections are
edges**, with edge weight = |w_avg| (absolute averaged weight value after
donor normalisation).

This replaces the thesis Algorithm 3.2 which used individual weight
parameters as vertices (~89K vertices, ~8M edges for MNIST).  The neuron
graph is orders of magnitude smaller:

  MNIST [784, 100, 100, 10]:
    Old: 89,610 vertices, ~8M edges  → ~500 MB CPU RAM
    New:    994 vertices, ~89K edges → < 1 MB CPU RAM
"""

from __future__ import annotations

import numpy as np
import torch
import igraph as ig

from src.network import FeedForwardNet


# ------------------------------------------------------------------
# Donor normalisation  (thesis §3.3: w1 ← (sum(w0)/sum(w1)) * w1)
# ------------------------------------------------------------------

def normalize_donor(w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    """Scale *w1* so its absolute-value sum matches that of *w0*.

    Parameters
    ----------
    w0 : flat weight tensor of the parent
    w1 : flat weight tensor of the donor

    Returns
    -------
    Scaled copy of *w1*.
    """
    s0 = w0.abs().sum()
    s1 = w1.abs().sum()
    if s1 == 0:
        return w1.clone()
    return (s0 / s1) * w1


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _param_layout(layer_sizes: list[int]) -> tuple[list[tuple[int, int, int, int]], int]:
    """Compute flat-vector offsets for each Linear layer's weight and bias.

    Returns
    -------
    layers : list of (weight_offset, bias_offset, n_in, n_out) per layer
    total  : total number of parameters
    """
    layers: list[tuple[int, int, int, int]] = []
    offset = 0
    for li in range(len(layer_sizes) - 1):
        n_in = layer_sizes[li]
        n_out = layer_sizes[li + 1]
        w_off = offset
        b_off = offset + n_out * n_in
        layers.append((w_off, b_off, n_in, n_out))
        offset = b_off + n_out
    return layers, offset


def _neuron_offsets(layer_sizes: list[int]) -> list[int]:
    """Return the starting vertex index for each layer's neurons."""
    offsets = [0]
    for s in layer_sizes[:-1]:
        offsets.append(offsets[-1] + s)
    return offsets


# ------------------------------------------------------------------
# Core: build neuron-level proximity graph
# ------------------------------------------------------------------

def build_neuron_graph(
    net0: FeedForwardNet,
    net1: FeedForwardNet,
) -> tuple[ig.Graph, torch.Tensor]:
    """Build a neuron-level proximity graph for a (parent, donor) pair.

    Steps:
      1. Normalise donor: w1 ← (Σ|w0| / Σ|w1|) · w1
      2. Average: w_avg = (w0 + w1) / 2
      3. Build graph: neurons as vertices, |w_avg| as edge weights

    Parameters
    ----------
    net0 : parent network
    net1 : donor network (will not be mutated)

    Returns
    -------
    (igraph.Graph, w_avg) — undirected weighted graph and the flat averaged
    weight tensor (CPU).  w_avg is needed by the FOS builder for
    strength-based boundary-weight inclusion.
    """
    assert net0.layer_sizes == net1.layer_sizes
    layer_sizes = net0.layer_sizes

    # Compute averaged weights on GPU, then move to CPU for graph building
    w0 = net0.get_weights()
    w1 = net1.get_weights()
    w1_norm = normalize_donor(w0, w1)
    w_avg = ((w0 + w1_norm) / 2.0).cpu()
    del w0, w1, w1_norm

    total_neurons = sum(layer_sizes)
    offsets = _neuron_offsets(layer_sizes)
    layout, _ = _param_layout(layer_sizes)

    all_src: list[np.ndarray] = []
    all_dst: list[np.ndarray] = []
    all_wt: list[np.ndarray] = []

    for li, (w_off, _b_off, n_in, n_out) in enumerate(layout):
        src_base = offsets[li]
        dst_base = offsets[li + 1]

        # Extract weight matrix: (n_out, n_in) — already on CPU
        W = w_avg[w_off : w_off + n_out * n_in].reshape(n_out, n_in).abs().numpy()

        # Build edge list with numpy (no GPU needed)
        jj, ii = np.mgrid[:n_out, :n_in]
        strengths = W.ravel()
        src = (src_base + ii.ravel()).astype(np.int32)
        dst = (dst_base + jj.ravel()).astype(np.int32)

        # Filter zero-weight edges (rare but possible)
        mask = strengths > 0
        all_src.append(src[mask])
        all_dst.append(dst[mask])
        all_wt.append(strengths[mask].astype(np.float32))

    if not all_src:
        return ig.Graph(n=total_neurons, directed=False), w_avg

    src_np = np.concatenate(all_src)
    dst_np = np.concatenate(all_dst)
    wt_np = np.concatenate(all_wt)

    edge_array = np.column_stack([src_np, dst_np])
    g = ig.Graph(n=total_neurons, edges=edge_array, directed=False)
    g.es["weight"] = wt_np

    return g, w_avg


def neuron_communities_to_weight_fos(
    communities: list[list[int]],
    layer_sizes: list[int],
    w_avg: torch.Tensor | None = None,
    boundary_percentile: float = 0.95,
) -> list[list[int]]:
    """Convert neuron communities into a weight-parameter FOS.

    Inclusion rules for each community C:
      - **Biases**: always included for neurons in C.
      - **Internal weights** (both source and destination neuron in C):
        always included.
      - **Boundary weights** (only one endpoint in C): included only if
        the absolute averaged weight value is in the top
        ``(1 - boundary_percentile)`` fraction of that layer's weight
        magnitudes.  Included in the community of the connected neuron.

    The FOS is NOT a strict partition — boundary weights may appear in
    zero, one, or two FOS elements.  This is fine for ROEM, which treats
    each element as an independent crossover mask to evaluate.

    Parameters
    ----------
    communities : list of neuron-index lists (from Leiden).
    layer_sizes : network architecture.
    w_avg : flat averaged weight tensor (CPU). When provided, boundary
        weights are included by strength; when None, falls back to random
        ``1/n_communities`` inclusion for backwards compatibility.
    boundary_percentile : quantile threshold (0-1). Boundary weights with
        |w_avg| >= this percentile of the layer are included. Default 0.8
        (top 20%).

    Returns
    -------
    FOS — list of sorted flat weight-index lists.
    """
    offsets = _neuron_offsets(layer_sizes)
    layout, _ = _param_layout(layer_sizes)
    n_comm = len(communities)

    # Map each neuron to its community index
    neuron_to_comm: dict[int, int] = {}
    for ci, members in enumerate(communities):
        for neuron in members:
            neuron_to_comm[neuron] = ci

    fos_elements: list[list[int]] = [[] for _ in range(n_comm)]

    # Precompute per-layer boundary thresholds from weight magnitudes
    layer_thresholds: list[float] = []
    if w_avg is not None:
        for w_off, _b_off, n_in, n_out in layout:
            layer_w = w_avg[w_off : w_off + n_out * n_in].abs()
            threshold = torch.quantile(layer_w, boundary_percentile).item()
            layer_thresholds.append(threshold)
    else:
        import random as _random
        p_boundary = 1.0 / max(n_comm, 1)

    for li, (w_off, b_off, n_in, n_out) in enumerate(layout):
        src_base = offsets[li]
        dst_base = offsets[li + 1]

        for j in range(n_out):
            dst_neuron = dst_base + j
            dst_ci = neuron_to_comm[dst_neuron]

            # Bias: always include in destination neuron's community
            fos_elements[dst_ci].append(b_off + j)

            # Weights: W[j, i] connects src neuron (src_base+i) → dst neuron
            for i in range(n_in):
                src_neuron = src_base + i
                src_ci = neuron_to_comm[src_neuron]
                flat_idx = w_off + j * n_in + i

                if src_ci == dst_ci:
                    # Internal weight: both endpoints in same community
                    fos_elements[dst_ci].append(flat_idx)
                elif w_avg is not None:
                    # Boundary weight: include if |w_avg| in top 20% of layer
                    if abs(w_avg[flat_idx].item()) >= layer_thresholds[li]:
                        fos_elements[dst_ci].append(flat_idx)
                        fos_elements[src_ci].append(flat_idx)
                else:
                    # Fallback: random inclusion with prob 1/K
                    if _random.random() < p_boundary:
                        fos_elements[dst_ci].append(flat_idx)
                    if _random.random() < p_boundary:
                        fos_elements[src_ci].append(flat_idx)

    return [sorted(elem) for elem in fos_elements if elem]
