"""Tests for src/community_detection.py — Leiden FOS construction."""

import pytest
import igraph as ig

from src.community_detection import build_fos, build_fos_from_graph


# ── Helpers ──────────────────────────────────────────────────────────

def _fos_covers_all(fos: list[list[int]], n: int) -> bool:
    """Check that FOS is a partition of [0, n)."""
    all_indices = sorted(idx for subset in fos for idx in subset)
    return all_indices == list(range(n))


def _fos_mutually_exclusive(fos: list[list[int]]) -> bool:
    """Check that FOS subsets are disjoint."""
    seen: set[int] = set()
    for subset in fos:
        for idx in subset:
            if idx in seen:
                return False
            seen.add(idx)
    return True


# ── Basic properties ─────────────────────────────────────────────────

class TestFOSProperties:
    def test_covers_all_indices(self):
        """Every weight index must appear in exactly one FOS element."""
        # Two cliques of 4 connected by nothing → 2 communities
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
                 (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7)]
        weights = [1.0] * len(edges)
        fos, _ = build_fos(edges, weights, n_weights=8)
        assert _fos_covers_all(fos, 8)

    def test_mutually_exclusive(self):
        edges = [(0, 1), (2, 3)]
        weights = [1.0, 1.0]
        fos, _ = build_fos(edges, weights, n_weights=4)
        assert _fos_mutually_exclusive(fos)

    def test_subsets_are_sorted(self):
        edges = [(3, 2), (1, 0)]
        weights = [1.0, 1.0]
        fos, _ = build_fos(edges, weights, n_weights=4)
        for subset in fos:
            assert subset == sorted(subset)

    def test_fos_sorted_by_first_element(self):
        edges = [(0, 1), (2, 3)]
        weights = [1.0, 1.0]
        fos, _ = build_fos(edges, weights, n_weights=4)
        first_elements = [s[0] for s in fos]
        assert first_elements == sorted(first_elements)


# ── Known community structure ────────────────────────────────────────

class TestKnownCommunities:
    def test_two_disconnected_cliques(self):
        """Two fully-connected cliques with no inter-edges → 2 communities."""
        # Clique A: {0, 1, 2}  Clique B: {3, 4, 5}
        edges = [(0, 1), (0, 2), (1, 2),
                 (3, 4), (3, 5), (4, 5)]
        weights = [1.0] * 6
        fos, _ = build_fos(edges, weights, n_weights=6)

        assert _fos_covers_all(fos, 6)
        assert _fos_mutually_exclusive(fos)
        # Should find exactly 2 communities matching the cliques
        fos_sets = [set(s) for s in fos]
        assert {0, 1, 2} in fos_sets
        assert {3, 4, 5} in fos_sets

    def test_two_cliques_weak_bridge(self):
        """Two cliques connected by a single weak edge → still 2 communities."""
        edges = [(0, 1), (0, 2), (1, 2),       # clique A
                 (3, 4), (3, 5), (4, 5),       # clique B
                 (2, 3)]                        # weak bridge
        weights = [10.0, 10.0, 10.0,
                   10.0, 10.0, 10.0,
                   0.001]
        fos, _ = build_fos(edges, weights, n_weights=6)

        assert _fos_covers_all(fos, 6)
        fos_sets = [set(s) for s in fos]
        assert {0, 1, 2} in fos_sets
        assert {3, 4, 5} in fos_sets

    def test_three_components(self):
        """Three disconnected pairs → 3 communities (at least)."""
        edges = [(0, 1), (2, 3), (4, 5)]
        weights = [1.0, 1.0, 1.0]
        fos, _ = build_fos(edges, weights, n_weights=6)

        assert _fos_covers_all(fos, 6)
        assert _fos_mutually_exclusive(fos)
        fos_sets = [set(s) for s in fos]
        assert {0, 1} in fos_sets
        assert {2, 3} in fos_sets
        assert {4, 5} in fos_sets

    def test_single_clique(self):
        """Fully connected graph → single community."""
        n = 5
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        weights = [1.0] * len(edges)
        fos, _ = build_fos(edges, weights, n_weights=n)

        assert _fos_covers_all(fos, n)
        assert len(fos) == 1
        assert set(fos[0]) == set(range(n))


# ── Edge cases ──────────────────────────────────────────────────────

class TestEdgeCases:
    def test_no_edges(self):
        """No edges → every vertex is its own singleton community."""
        fos, _ = build_fos([], [], n_weights=5)
        assert _fos_covers_all(fos, 5)
        assert _fos_mutually_exclusive(fos)
        assert all(len(s) == 1 for s in fos)
        assert len(fos) == 5

    def test_isolated_vertices_included(self):
        """Isolated vertices (no edges) still appear in the FOS."""
        # Only vertices 0-1 connected; 2-4 are isolated
        edges = [(0, 1)]
        weights = [1.0]
        fos, _ = build_fos(edges, weights, n_weights=5)
        assert _fos_covers_all(fos, 5)

    def test_single_vertex(self):
        fos, _ = build_fos([], [], n_weights=1)
        assert fos == [[0]]

    def test_single_edge(self):
        fos, _ = build_fos([(0, 1)], [1.0], n_weights=2)
        assert _fos_covers_all(fos, 2)
        # Single edge → single community
        assert len(fos) == 1
        assert set(fos[0]) == {0, 1}


# ── Weighted edges ──────────────────────────────────────────────────

class TestWeightedEdges:
    def test_weights_influence_partition(self):
        """Strong intra-cluster vs weak inter-cluster should separate."""
        # 4 vertices: {0,1} strongly connected, {2,3} strongly connected
        # Weak cross-connections
        edges = [(0, 1), (2, 3), (0, 2), (1, 3)]
        weights = [10.0, 10.0, 0.01, 0.01]
        fos, _ = build_fos(edges, weights, n_weights=4)

        assert _fos_covers_all(fos, 4)
        fos_sets = [set(s) for s in fos]
        assert {0, 1} in fos_sets
        assert {2, 3} in fos_sets


# ── build_fos_from_graph convenience ────────────────────────────────

class TestBuildFOSFromGraph:
    def test_matches_build_fos(self):
        """Convenience wrapper should produce the same result."""
        edges = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
        weights = [1.0] * 6
        fos_direct, _ = build_fos(edges, weights, n_weights=6)

        g = ig.Graph(n=6, edges=edges, directed=False)
        g.es["weight"] = weights
        fos_graph, _ = build_fos_from_graph(g)

        assert fos_direct == fos_graph

    def test_empty_graph(self):
        g = ig.Graph(n=3, edges=[], directed=False)
        fos, _ = build_fos_from_graph(g)
        assert _fos_covers_all(fos, 3)
        assert len(fos) == 3
