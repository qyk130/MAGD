"""Problem registry for MAGD experiments.

Stores problem-specific data (what the problem *is*): network architecture,
loss function, weight init, data loader, and a batch size tied to the dataset.

Method hyperparameters (how the experiment is run — ROEM schedule, optimizer,
Leiden resolution, warmup, boosting, etc.) live in ``ExperimentConfig`` in
``src/experiment.py``; per-problem method-tuning overrides live in
``PROBLEM_METHOD_DEFAULTS`` there too.

Usage
-----
    from src.problem import get_problem, resolve_problem, all_tags

    spec = get_problem("mnist_parity")
    spec = resolve_problem("parity", n_bits=8)   # ExperimentConfig compat

    (train_d, train_l), (val_d, val_l), (test_d, test_l) = spec.load_data()

Adding a new problem
--------------------
    1. Create your dataset module (e.g. src/my_problem.py).
    2. Write a loader function: (root: str) → SplitTuple.
    3. Call register() at the bottom of *this* file.
    4. If the problem needs tuned method hyperparameters, add an entry to
       ``PROBLEM_METHOD_DEFAULTS`` in src/experiment.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

# ((train_data, train_labels), (val_data, val_labels), (test_data|None, test_labels|None))
SplitTuple = tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor | None, torch.Tensor | None],
]


@dataclass
class ProblemSpec:
    """Problem-inherent specification.

    Contains *only* fields that are intrinsic to the problem: identity,
    network shape, loss, weight init, data loader, and dataset-sized
    batch size. Method hyperparameters live in ``ExperimentConfig``.
    """

    # Identity
    tag: str
    display_name: str
    col_header: str

    # Network (defined by the problem's input/output shape and task type)
    layer_sizes: list[int]
    loss: str   # "mse" | "bce" | "ce"
    init: str   # "normal" | "kaiming"

    # Data loader (private; call load_data() instead)
    _load_fn: Callable[[str], SplitTuple] = field(repr=False)

    # Batch size — tied to dataset size, so problem-specific
    batch_size: int = 64

    def load_data(self, root: str = "data") -> SplitTuple:
        """Load train / val / test splits for this problem."""
        return self._load_fn(root)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, ProblemSpec] = {}


def register(spec: ProblemSpec) -> ProblemSpec:
    """Register a ProblemSpec.  Returns the spec for convenience."""
    if spec.tag in _REGISTRY:
        raise ValueError(f"Problem '{spec.tag}' is already registered.")
    _REGISTRY[spec.tag] = spec
    return spec


def get_problem(tag: str) -> ProblemSpec:
    """Look up a ProblemSpec by tag."""
    if tag not in _REGISTRY:
        raise ValueError(
            f"Unknown problem tag '{tag}'. "
            f"Registered tags: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[tag]


def resolve_problem(problem: str, n_bits: int = 8, k_digits: int = 2) -> ProblemSpec:
    """Map an ExperimentConfig (problem, n_bits, k_digits) triple to a ProblemSpec."""
    if problem == "parity":
        return get_problem(f"{n_bits}bit")
    if problem == "mnist_parity":
        tag = "mnist_parity" if k_digits == 2 else f"mnist_parity_{k_digits}"
        return get_problem(tag)
    if problem == "hiff":
        return get_problem(f"hiff_{n_bits}")
    return get_problem(problem)


def all_tags() -> list[str]:
    """Return all registered problem tags in insertion order."""
    return list(_REGISTRY)


# ---------------------------------------------------------------------------
# Built-in problem loaders
# ---------------------------------------------------------------------------

def _load_parity(n_bits: int, root: str) -> SplitTuple:
    from src.parity import make_parity_dataset
    data, labels = make_parity_dataset(n_bits)
    return (data, labels), (data, labels), (None, None)  # val = train; no test


def _load_mnist(root: str) -> SplitTuple:
    from src.mnist import make_mnist_splits
    (tr_d, tr_l), (v_d, v_l), (te_d, te_l) = make_mnist_splits(root=root)
    return (tr_d, tr_l), (v_d, v_l), (te_d, te_l)


def _load_hiff(n_bits: int, root: str) -> SplitTuple:
    from src.hiff import make_hiff_dataset
    data, labels = make_hiff_dataset(n_bits)
    return (data, labels), (data, labels), (None, None)  # val = train; no test


def _load_mnist_parity(k: int, root: str) -> SplitTuple:
    from src.mnist_parity import make_mnist_parity_splits
    (tr_d, tr_l), (v_d, v_l), (te_d, te_l) = make_mnist_parity_splits(
        n_train=50_000, n_val=10_000, n_test=10_000, k=k, root=root,
    )
    return (tr_d, tr_l), (v_d, v_l), (te_d, te_l)


# ---------------------------------------------------------------------------
# Built-in registrations
# ---------------------------------------------------------------------------

for _n in (8, 10, 12, 14, 16, 20, 22):
    register(ProblemSpec(
        tag=f"{_n}bit",
        display_name=f"{_n}-bit parity",
        col_header=f"{_n}-bit MSE",
        layer_sizes=[_n, _n, _n, _n, 1],
        loss="bce",
        init="kaiming",
        _load_fn=lambda root, n=_n: _load_parity(n, root),
        batch_size=2**(_n - 2),
    ))

register(ProblemSpec(
    tag="mnist",
    display_name="MNIST",
    col_header="MNIST loss",
    layer_sizes=[784, 300, 300, 300, 10],
    loss="ce",
    init="kaiming",
    _load_fn=_load_mnist,
    batch_size=2048,
))

for _n in (8, 16, 32):
    register(ProblemSpec(
        tag=f"hiff_{_n}",
        display_name=f"{_n}-bit HIFF",
        col_header=f"{_n}-bit HIFF MSE",
        layer_sizes=[_n, 2 * _n, 2 * _n, 2 * _n, 1],
        loss="bce",
        init="kaiming",
        _load_fn=lambda root, n=_n: _load_hiff(n, root),
        batch_size=min(2 ** (_n - 2), 2048),
    ))

for _k in (2, 3, 4):
    _tag = "mnist_parity" if _k == 2 else f"mnist_parity_{_k}"
    register(ProblemSpec(
        tag=_tag,
        display_name=f"MNIST parity (k={_k})",
        col_header=f"MNIST-par-{_k} loss",
        layer_sizes=[_k * 784, 300, 300, 300, 1],
        loss="bce",
        init="kaiming",
        _load_fn=lambda root, k=_k: _load_mnist_parity(k, root),
        batch_size=2048,
    ))
