"""Community detection via Leiden algorithm — FOS construction.

Wraps leidenalg to partition a proximity graph into communities.
Supports both neuron-level graphs (new) and weight-level graphs (legacy).

The output is a flat (marginal product) FOS: subsets are mutually exclusive
and their union covers all weight indices.
"""

from __future__ import annotations

import logging
from typing import Sequence

import igraph as ig
import leidenalg

from src.weight_proximity import neuron_communities_to_weight_fos

logger = logging.getLogger(__name__)


def _merge_to_target(fos: list[list[int]], target: int) -> list[list[int]]:
    """Merge smallest FOS elements pairwise until at most *target* remain."""
    fos = [list(s) for s in fos]
    fos.sort(key=len, reverse=True)
    while len(fos) > target:
        a = fos.pop()
        b = fos.pop()
        merged = sorted(a + b)
        lo, hi = 0, len(fos)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(fos[mid]) > len(merged):
                lo = mid + 1
            else:
                hi = mid
        fos.insert(lo, merged)
    return fos


def _leiden(
    graph: ig.Graph,
    resolution: float | None = None,
) -> list[list[int]]:
    """Run Leiden on *graph* and return vertex communities.

    Parameters
    ----------
    resolution : if set, use RBConfigurationVertexPartition with this
        resolution_parameter (>1 → more communities, <1 → fewer).
        None falls back to standard ModularityVertexPartition.
    """
    weights = "weight" if graph.ecount() > 0 else None
    if resolution is not None:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights,
            resolution_parameter=resolution,
            seed=0,
        )
    else:
        partition = leidenalg.find_partition(
            graph, leidenalg.ModularityVertexPartition, weights=weights, seed=0,
        )
    q = partition.modularity
    logger.debug("Leiden: Q=%.4f, %d communities", q, len(partition))
    return [list(members) for members in partition if members], q


def build_fos(
    edges: Sequence[tuple[int, int]],
    edge_weights: Sequence[float],
    n_weights: int,
    *,
    leiden_resolution: float | None = None,
    max_communities: int | None = None,
) -> list[list[int]]:
    """Run Leiden community detection and return a Marginal Product FOS.

    Parameters
    ----------
    edges : list of (src, dst) pairs.
    edge_weights : interaction strengths for each edge (>= 0).
    n_weights : total number of vertices.
    leiden_resolution : resolution for RBConfigurationVertexPartition.
        None = standard ModularityVertexPartition.
    max_communities : if set, merge smallest communities until at most
        this many remain.

    Returns
    -------
    FOS — list of subsets, each a sorted list of vertex indices.
    Every index in [0, n_weights) appears in exactly one subset.
    """
    g = ig.Graph(n=n_weights, edges=list(edges), directed=False)
    g.es["weight"] = list(edge_weights)

    communities, q = _leiden(g, resolution=leiden_resolution)
    fos = [sorted(c) for c in communities]

    if max_communities is not None and len(fos) > max_communities:
        fos = _merge_to_target(fos, max_communities)
    fos.sort(key=lambda s: s[0])
    return fos, q


def build_fos_from_neuron_graph(
    graph: ig.Graph,
    layer_sizes: list[int],
    *,
    leiden_resolution: float | None = None,
    max_communities: int | None = None,
    w_avg: "torch.Tensor | None" = None,
) -> list[list[int]]:
    """Run Leiden on a **neuron-level** graph and return a weight-parameter FOS.

    1. Leiden partitions neurons into communities.
    2. Each community is converted to a weight-index mask: all incoming
       weights + bias of every neuron in the community.

    Parameters
    ----------
    graph : undirected weighted neuron graph (from :func:`build_neuron_graph`).
    layer_sizes : network architecture (needed for index conversion).
    leiden_resolution : resolution for RBConfigurationVertexPartition.
        None = standard ModularityVertexPartition.
    max_communities : if set, merge smallest FOS elements until at most
        this many remain.
    w_avg : flat averaged weight tensor (CPU). When provided, boundary
        weights are included by strength (top 20% of layer) instead of
        randomly.

    Returns
    -------
    FOS — list of sorted flat weight-index lists.
    """
    neuron_communities, q = _leiden(graph, resolution=leiden_resolution)

    fos = neuron_communities_to_weight_fos(neuron_communities, layer_sizes, w_avg=w_avg)

    if max_communities is not None and len(fos) > max_communities:
        fos = _merge_to_target(fos, max_communities)

    fos.sort(key=lambda s: s[0])
    return fos, q


def build_fos_from_graph(
    graph: ig.Graph,
    *,
    leiden_resolution: float | None = None,
    max_communities: int | None = None,
) -> list[list[int]]:
    """Run Leiden directly on a weight-level igraph.Graph (legacy path).

    Parameters
    ----------
    graph : undirected weighted graph where vertices = weight parameters.
    leiden_resolution : resolution for RBConfigurationVertexPartition.
        None = standard ModularityVertexPartition.
    max_communities : if set, merge smallest communities until at most
        this many remain.

    Returns
    -------
    FOS — list of sorted flat weight-index lists.
    """
    neuron_communities, q = _leiden(graph, resolution=leiden_resolution)
    fos = [sorted(c) for c in neuron_communities]

    if max_communities is not None and len(fos) > max_communities:
        fos = _merge_to_target(fos, max_communities)

    fos.sort(key=lambda s: s[0])
    return fos, q
