"""Configuration dataclass for MAGD (thesis §3.6.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.roem import ROEMConfig


@dataclass
class MAGDConfig:
    """All hyperparameters for the MAGD algorithm.

    Defaults match thesis §3.6.3 exactly.
    """

    # --- Network architecture ---
    layer_sizes: list[int] = field(default_factory=lambda: [8, 8, 8, 8, 1])
    # Weight init: "normal" = Gaussian(0,1) for parity, "kaiming" for MNIST
    init: str = "normal"
    # Loss: "mse" = sigmoid + MSE for parity, "ce" = softmax + cross-entropy for MNIST
    loss: str = "mse"
    # Hidden-layer activation function
    activation: str = "relu"

    # --- Population ---
    population_size: int = 10
    max_evaluations: int = 1_000_000

    # --- ROEM ---
    roem: ROEMConfig = field(default_factory=ROEMConfig)

    # --- Neuron alignment ---
    # "none": no alignment
    # "neuron_similarity": thesis Algorithm 3.4 (activation-based greedy matching)
    # "rebasin": Git Re-Basin weight matching (Ainsworth et al. 2023)
    alignment: str = "none"

    # --- Community detection ---
    # Leiden resolution parameter for RBConfigurationVertexPartition.
    # Higher values → more communities; lower → fewer.
    # Default 1.0 ≈ standard modularity.  MNIST sweet-spot: ~1.0075 → ~10
    # communities.  None = use standard ModularityVertexPartition.
    leiden_resolution: float | None = None
    # Maximum FOS elements after Leiden.  None = use all communities from
    # modularity.  When set, smallest communities are merged pairwise
    # until at most this many remain.
    max_communities: int | None = None
    # Target recovery rate for adaptive resolution.
    # None = no adaptation; float = adjust leiden_resolution each generation
    # so that the fraction of FOS rollouts that improve stays near this target.
    # Below target → increase resolution (more communities, less destructive).
    # Above target → decrease resolution (fewer communities, more exploratory).
    target_recovery_rate: float | None = None

    # --- Population warmup ---
    # Train each individual with Adam for this many epochs before starting
    # the EA loop.  0 = no warmup (random init).  Used for MNIST.
    warmup_epochs: int = 0
    # Prune each individual after warmup using Effective Model Pruning
    # (inverse Simpson index per layer).  Only applies when warmup_epochs > 0.
    warmup_prune: bool = True

    # --- Adaptive LR ---
    # Epoch-wise adaptive LR is now configured in ROEMConfig directly.
    # Kept here for backwards compatibility with experiment scripts.
    adaptive_rollout_lr: bool = False
    adaptive_finetune_lr: bool = False

    # --- Boosting ---
    # Per-individual sample reweighting: misclassified samples are sampled
    # more often in subsequent ROEM training.
    boosting: bool = True
    boosting_factor: float = 3.0  # weight multiplier for misclassified samples

    # --- Neuron group dropout ---
    # 0 = disabled.  >1 = number of fixed groups per hidden layer; each epoch
    # n_drop random groups are zeroed out with rescaling (like standard dropout).
    neuron_dropout_groups: int = 0
    # Number of groups to freeze per epoch (must be < neuron_dropout_groups).
    neuron_dropout_n_drop: int = 1

    # --- Label smoothing ---
    # Smooths one-hot training labels: y = y*(1-ε) + ε/K.  Only for CE loss.
    label_smoothing: float = 0.1

    # --- Reproducibility ---
    seed: int | None = None
