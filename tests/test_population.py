"""Tests for src/population.py — population management and selection."""

import math
import random
from collections import Counter

import pytest
import torch

from src.network import FeedForwardNet
from src.population import (
    Population,
    rank_proportional_selection,
    random_selection,
    create_population,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def pop3():
    """Population of 3 networks with known fitnesses."""
    torch.manual_seed(0)
    nets = [FeedForwardNet([4, 3, 1]) for _ in range(3)]
    pop = Population(nets)
    pop.set_fitness(0, 0.5)   # medium
    pop.set_fitness(1, 0.1)   # best
    pop.set_fitness(2, 0.9)   # worst
    return pop


@pytest.fixture
def dummy_data():
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    y = torch.rand(16, 1)
    return x, y


# ── Basic properties ─────────────────────────────────────────────────

class TestBasicProperties:
    def test_len(self, pop3):
        assert len(pop3) == 3

    def test_getitem(self, pop3):
        assert isinstance(pop3[0], FeedForwardNet)

    def test_setitem(self, pop3):
        new_net = FeedForwardNet([4, 3, 1])
        pop3[0] = new_net
        assert pop3[0] is new_net

    def test_individuals_list(self, pop3):
        assert len(pop3.individuals) == 3

    def test_rejects_empty(self):
        with pytest.raises(AssertionError):
            Population([])


# ── Fitness tracking ────────────────────────────────────────────────

class TestFitnessTracking:
    def test_initial_fitness_is_inf(self):
        torch.manual_seed(0)
        pop = Population([FeedForwardNet([2, 1])])
        assert pop.get_fitness(0) == float("inf")

    def test_set_get_fitness(self, pop3):
        assert pop3.get_fitness(0) == 0.5
        assert pop3.get_fitness(1) == 0.1
        assert pop3.get_fitness(2) == 0.9

    def test_fitnesses_property(self, pop3):
        assert pop3.fitnesses == [0.5, 0.1, 0.9]

    def test_fitnesses_is_copy(self, pop3):
        f = pop3.fitnesses
        f[0] = 999.0
        assert pop3.get_fitness(0) == 0.5


# ── Best individual ─────────────────────────────────────────────────

class TestBestIndividual:
    def test_best_idx(self, pop3):
        assert pop3.best_idx == 1  # fitness 0.1

    def test_best_fitness(self, pop3):
        assert pop3.best_fitness == 0.1

    def test_best_individual(self, pop3):
        assert pop3.best_individual is pop3[1]

    def test_best_updates_after_set_fitness(self, pop3):
        pop3.set_fitness(2, 0.01)  # make worst → best
        assert pop3.best_idx == 2
        assert pop3.best_fitness == 0.01


# ── Avg fitness ─────────────────────────────────────────────────────

class TestAvgFitness:
    def test_avg_fitness(self, pop3):
        expected = (0.5 + 0.1 + 0.9) / 3
        assert math.isclose(pop3.avg_fitness, expected, rel_tol=1e-6)


# ── Evaluation ──────────────────────────────────────────────────────

class TestEvaluation:
    def test_evaluate_all(self, pop3, dummy_data):
        x, y = dummy_data
        pop3.evaluate_all(x, y)
        for i in range(len(pop3)):
            f = pop3.get_fitness(i)
            assert f >= 0.0
            assert f != float("inf")

    def test_evaluate_all_updates_evals(self, pop3, dummy_data):
        x, y = dummy_data
        pop3.evaluate_all(x, y)
        assert pop3.evals_used == 3  # 3 individuals, 1 full-dataset eval each

    def test_evaluate_individual(self, pop3, dummy_data):
        x, y = dummy_data
        mse = pop3.evaluate_individual(0, x, y)
        assert mse >= 0.0
        assert pop3.get_fitness(0) == mse

    def test_evaluate_individual_updates_evals(self, pop3, dummy_data):
        x, y = dummy_data
        pop3.evaluate_individual(0, x, y)
        assert pop3.evals_used == 1  # 1 full-dataset evaluation


# ── Budget tracking ─────────────────────────────────────────────────

class TestBudgetTracking:
    def test_initial_evals_zero(self, pop3):
        assert pop3.evals_used == 0

    def test_add_evals(self, pop3):
        pop3.add_evals(100)
        assert pop3.evals_used == 100
        pop3.add_evals(50)
        assert pop3.evals_used == 150

    def test_set_evals(self, pop3):
        pop3.evals_used = 500
        assert pop3.evals_used == 500

    def test_cumulative_tracking(self, pop3, dummy_data):
        x, y = dummy_data
        pop3.evaluate_individual(0, x, y)
        pop3.add_evals(200)
        pop3.evaluate_individual(1, x, y)
        assert pop3.evals_used == 1 + 200 + 1  # two evals + 200 added


# ── Rank proportional selection ─────────────────────────────────────

class TestRankProportionalSelection:
    def test_returns_valid_index(self, pop3):
        random.seed(0)
        for _ in range(50):
            idx = rank_proportional_selection(pop3)
            assert 0 <= idx < len(pop3)

    def test_biased_toward_best(self, pop3):
        """Best individual (idx 1, fitness 0.1) should be selected most often."""
        random.seed(42)
        counts = Counter(rank_proportional_selection(pop3) for _ in range(3000))
        # idx 1 has rank 3 (best), idx 0 has rank 2, idx 2 has rank 1
        # Expected probs: 3/6=0.5, 2/6=0.33, 1/6=0.17
        assert counts[1] > counts[0] > counts[2]

    def test_all_individuals_selectable(self, pop3):
        """Even the worst individual should be selected sometimes."""
        random.seed(123)
        selected = set(rank_proportional_selection(pop3) for _ in range(1000))
        assert selected == {0, 1, 2}

    def test_single_individual(self):
        torch.manual_seed(0)
        pop = Population([FeedForwardNet([2, 1])])
        pop.set_fitness(0, 1.0)
        assert rank_proportional_selection(pop) == 0

    def test_equal_fitness(self):
        """Equal fitness → equal rank → uniform selection."""
        torch.manual_seed(0)
        nets = [FeedForwardNet([2, 1]) for _ in range(3)]
        pop = Population(nets)
        for i in range(3):
            pop.set_fitness(i, 0.5)
        random.seed(0)
        counts = Counter(rank_proportional_selection(pop) for _ in range(3000))
        # Ranks are 1, 2, 3 (arbitrary order for equal fitness)
        # All should be selected, none should dominate excessively
        for c in counts.values():
            assert c > 500  # each should get at least ~1/3


# ── Random selection ────────────────────────────────────────────────

class TestRandomSelection:
    def test_returns_valid_index(self, pop3):
        random.seed(0)
        for _ in range(50):
            idx = random_selection(pop3)
            assert 0 <= idx < len(pop3)

    def test_roughly_uniform(self, pop3):
        random.seed(42)
        counts = Counter(random_selection(pop3) for _ in range(3000))
        for c in counts.values():
            assert 800 < c < 1200  # ~1000 each


# ── Pairwise cosine similarity ──────────────────────────────────────

class TestCosineSimlarity:
    def test_identical_population(self):
        torch.manual_seed(0)
        net = FeedForwardNet([4, 3, 1])
        nets = [net.clone() for _ in range(5)]
        pop = Population(nets)
        sim = pop.pairwise_cosine_similarity()
        assert math.isclose(sim, 1.0, rel_tol=1e-4)

    def test_orthogonal_weights(self):
        """Two networks with orthogonal weight vectors → similarity ≈ 0."""
        n = FeedForwardNet([4, 3, 1])
        nw = n.num_weights
        w1 = torch.zeros(nw)
        w2 = torch.zeros(nw)
        w1[0] = 1.0
        w2[1] = 1.0
        n1 = FeedForwardNet([4, 3, 1])
        n2 = FeedForwardNet([4, 3, 1])
        n1.set_weights(w1)
        n2.set_weights(w2)
        pop = Population([n1, n2])
        sim = pop.pairwise_cosine_similarity()
        assert math.isclose(sim, 0.0, abs_tol=1e-6)

    def test_opposite_weights(self):
        """Negated weight vectors → cosine similarity = -1."""
        torch.manual_seed(5)
        n1 = FeedForwardNet([4, 3, 1])
        n2 = FeedForwardNet([4, 3, 1])
        n2.set_weights(-n1.get_weights())
        pop = Population([n1, n2])
        sim = pop.pairwise_cosine_similarity()
        assert math.isclose(sim, -1.0, rel_tol=1e-4)

    def test_single_individual(self):
        torch.manual_seed(0)
        pop = Population([FeedForwardNet([2, 1])])
        assert pop.pairwise_cosine_similarity() == 0.0

    def test_range(self):
        """Cosine similarity should be in [-1, 1]."""
        torch.manual_seed(7)
        nets = [FeedForwardNet([8, 8, 1]) for _ in range(10)]
        pop = Population(nets)
        sim = pop.pairwise_cosine_similarity()
        assert -1.0 <= sim <= 1.0


# ── Factory ─────────────────────────────────────────────────────────

class TestCreatePopulation:
    def test_correct_size(self):
        pop = create_population(10, [8, 8, 8, 8, 1])
        assert len(pop) == 10

    def test_correct_architecture(self):
        pop = create_population(3, [4, 3, 2, 1])
        for i in range(len(pop)):
            assert pop[i].layer_sizes == [4, 3, 2, 1]

    def test_different_weights(self):
        """Each individual should have different random weights."""
        pop = create_population(5, [4, 3, 1])
        w0 = pop[0].get_weights()
        w1 = pop[1].get_weights()
        assert not torch.allclose(w0, w1)

    def test_initial_fitness_inf(self):
        pop = create_population(3, [2, 1])
        for i in range(3):
            assert pop.get_fitness(i) == float("inf")

    def test_zero_evals(self):
        pop = create_population(3, [2, 1])
        assert pop.evals_used == 0
