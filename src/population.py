"""Population management for MAGD (thesis §3.3, §3.6).

Maintains a list of networks with fitness values, provides selection
operators, budget tracking, and population-level metrics.
"""

from __future__ import annotations

import random
from typing import Sequence

import torch

from src.network import FeedForwardNet


class Population:
    """A population of feedforward neural networks with fitness tracking.

    Parameters
    ----------
    networks : list of FeedForwardNet.
    """

    def __init__(self, networks: list[FeedForwardNet]) -> None:
        assert len(networks) > 0, "Population must have at least one individual"
        self._individuals: list[FeedForwardNet] = networks
        self._fitnesses: list[float] = [float("-inf")] * len(networks)  # accuracy, higher=better
        self._evals_used: int = 0

    # ------------------------------------------------------------------
    # Size / indexing
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._individuals)

    def __getitem__(self, idx: int) -> FeedForwardNet:
        return self._individuals[idx]

    def __setitem__(self, idx: int, net: FeedForwardNet) -> None:
        self._individuals[idx] = net

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------

    def get_fitness(self, idx: int) -> float:
        return self._fitnesses[idx]

    def set_fitness(self, idx: int, fitness: float) -> None:
        self._fitnesses[idx] = fitness

    @property
    def fitnesses(self) -> list[float]:
        return list(self._fitnesses)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_all(self, data: torch.Tensor, labels: torch.Tensor, metric: str = "neg_loss") -> None:
        """Evaluate fitness for every individual (higher is always better)."""
        for i, net in enumerate(self._individuals):
            self._fitnesses[i] = net.fitness(data, labels, metric)
            self._evals_used += 1  # one full dataset evaluation per individual

    def evaluate_individual(self, idx: int, data: torch.Tensor, labels: torch.Tensor, metric: str = "neg_loss") -> float:
        """Evaluate a single individual, update fitness, return fitness value."""
        f = self._individuals[idx].fitness(data, labels, metric)
        self._fitnesses[idx] = f
        self._evals_used += 1  # one full dataset evaluation
        return f

    # ------------------------------------------------------------------
    # Budget tracking
    # ------------------------------------------------------------------

    @property
    def evals_used(self) -> int:
        return self._evals_used

    @evals_used.setter
    def evals_used(self, value: int) -> None:
        self._evals_used = value

    def add_evals(self, n: int) -> None:
        """Add *n* full-dataset evaluations to the budget counter."""
        self._evals_used += n

    # ------------------------------------------------------------------
    # Best individual
    # ------------------------------------------------------------------

    @property
    def best_idx(self) -> int:
        """Index of the individual with highest accuracy."""
        return max(range(len(self._fitnesses)), key=lambda i: self._fitnesses[i])

    @property
    def best_fitness(self) -> float:
        return self._fitnesses[self.best_idx]

    @property
    def best_individual(self) -> FeedForwardNet:
        return self._individuals[self.best_idx]

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @property
    def avg_fitness(self) -> float:
        return sum(self._fitnesses) / len(self._fitnesses)

    def pairwise_cosine_similarity(self) -> float:
        """Average pairwise cosine similarity of weight vectors (thesis §3.4.4).

        Returns
        -------
        Mean cosine similarity across all (i, j) pairs with i < j.
        Returns 0.0 for a population of size 1.
        """
        n = len(self._individuals)
        if n < 2:
            return 0.0

        # Stack all weight vectors: (n, num_weights)
        weights = torch.stack([ind.get_weights() for ind in self._individuals])
        # Normalise rows
        norms = weights.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = weights / norms

        # Cosine similarity matrix
        cos_matrix = normed @ normed.t()  # (n, n)

        # Extract upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=weights.device), diagonal=1)
        return cos_matrix[mask].mean().item()

    # ------------------------------------------------------------------
    # Iteration helpers
    # ------------------------------------------------------------------

    @property
    def individuals(self) -> list[FeedForwardNet]:
        return self._individuals


# ------------------------------------------------------------------
# Selection operators
# ------------------------------------------------------------------

def rank_proportional_selection(pop: Population, exclude: int | None = None) -> int:
    """Select an individual index via rank-proportional selection.

    Individuals are ranked by fitness (higher fitness = higher rank).
    Selection probability is proportional to rank.

    Parameters
    ----------
    exclude : index to exclude from selection (e.g. the current individual
              so a donor is never the same as the parent).  Ignored when
              the population has only one member.

    Returns
    -------
    Index into the population.
    """
    n = len(pop)
    candidates = [i for i in range(n) if i != exclude] if (exclude is not None and n > 1) else list(range(n))

    # Rank: best (highest fitness) gets rank len(candidates), worst gets 1.
    sorted_candidates = sorted(candidates, key=lambda i: pop.get_fitness(i))
    ranks = {idx: pos + 1 for pos, idx in enumerate(sorted_candidates)}

    total = sum(ranks.values())
    r = random.random() * total
    cumulative = 0.0
    for i in candidates:
        cumulative += ranks[i]
        if cumulative >= r:
            return i
    return candidates[-1]  # fallback


def random_selection(pop: Population) -> int:
    """Select a random individual index (uniform).

    Returns
    -------
    Index into the population.
    """
    return random.randrange(len(pop))


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def create_population(
    size: int,
    layer_sizes: Sequence[int],
    device: torch.device | str | None = None,
    init: str = "normal",
    loss: str = "mse",
    batch_size: int = 2048,
    activation: str = "relu",
) -> Population:
    """Create an initial population of randomly-initialised networks.

    Parameters
    ----------
    size : number of individuals.
    layer_sizes : network architecture.
    device : target device (e.g. ``"cuda"``).  ``None`` keeps CPU default.
    init : weight initialisation scheme (``"normal"`` or ``"kaiming"``).
    loss : loss function (``"mse"`` or ``"ce"``).
    batch_size : training batch size, used as the chunk size for OOM fallback
        during full-dataset evaluation.
    activation : hidden-layer activation function (default ``"relu"``).

    Returns
    -------
    Population of initialised networks with inf fitness.
    """
    nets = [FeedForwardNet(layer_sizes, init=init, loss=loss, activation=activation) for _ in range(size)]
    for n in nets:
        n.eval_batch_size = batch_size
    if device is not None:
        nets = [n.to(device) for n in nets]
    return Population(nets)
