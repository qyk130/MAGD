"""MNIST parity dataset: k MNIST digits concatenated, label = parity of their digit sum.

Each sample is k MNIST images concatenated to a (k*784)-d vector.
Label = (d_1 + d_2 + ... + d_k) % 2, encoded as a scalar in {0.0, 1.0}.

Dataset construction (two phases):
  Phase 1 — coverage: every image in the source set appears in exactly one
    sample.  Images are shuffled and tiled into k-tuples; labels are the
    true digit-sum parity of each tuple.
  Phase 2 — stratified random: remaining samples use the stratified trick
    (pick k-1 digits uniformly, choose the k-th from even/odd pool) to
    guarantee a 50/50 label split over the random portion.
The two portions are then shuffled together.
"""

from __future__ import annotations

import torch


def make_mnist_parity_dataset(
    n_samples: int,
    k: int = 2,
    train: bool = True,
    root: str = "data",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample k-tuples of MNIST digits with full image coverage.

    Every image in the MNIST source set (train or test) appears in at
    least one sample (Phase 1).  Additional samples up to *n_samples* are
    drawn with the stratified method (Phase 2).

    Parameters
    ----------
    n_samples : total number of samples to generate.
    k : number of digit images per sample (default 2).
    train : if True, use the MNIST training set (60 000 images);
            otherwise the test set (10 000 images).
    root : directory for downloading / caching MNIST files.
    seed : RNG seed for reproducible sampling.

    Returns
    -------
    data   : Tensor of shape (n_samples, k*784), float32, values in [0, 1].
    labels : Tensor of shape (n_samples, 1), float32, values in {0.0, 1.0}.
             label = (d_1 + ... + d_k) % 2.
    """
    from torchvision import datasets

    mnist = datasets.MNIST(root, train=train, download=True)
    raw_data = mnist.data        # (N, 28, 28)  uint8
    raw_targets = mnist.targets  # (N,)         int64
    del mnist

    images = raw_data.float().view(-1, 784) / 255.0  # (N, 784)
    digits = raw_targets.long()                       # (N,)
    n_images = images.size(0)

    rng = torch.Generator()
    rng.manual_seed(seed)

    # ── Phase 1: coverage ─────────────────────────────────────────────
    # Shuffle all images, then tile into k-tuples so every image appears
    # in exactly one sample.  The last tuple may include a few repeats if
    # n_images is not a multiple of k.
    perm = torch.randperm(n_images, generator=rng)
    n_coverage = (n_images + k - 1) // k  # ceil(n_images / k)

    pad_needed = n_coverage * k - n_images
    if pad_needed > 0:
        pad_idx = perm[torch.randint(n_images, (pad_needed,), generator=rng)]
        perm = torch.cat([perm, pad_idx])

    coverage_idx = perm.view(n_coverage, k)  # (n_coverage, k)
    coverage_data = torch.cat(
        [images[coverage_idx[:, j]] for j in range(k)], dim=1
    )  # (n_coverage, k*784)
    digit_sum = sum(digits[coverage_idx[:, j]] for j in range(k))
    coverage_labels = (digit_sum % 2).float().unsqueeze(1)  # (n_coverage, 1)

    # ── Phase 2: stratified random samples ────────────────────────────
    n_remaining = max(0, n_samples - n_coverage)
    if n_remaining > 0:
        even_pool = (digits % 2 == 0).nonzero(as_tuple=True)[0]
        odd_pool  = (digits % 2 == 1).nonzero(as_tuple=True)[0]

        half = n_remaining // 2
        remainder_count = n_remaining - half

        def _sample_with_target(n: int, target_parity: int) -> list[torch.Tensor]:
            """Return k index tensors (each shape (n,)) with digit-sum parity == target_parity."""
            indices: list[torch.Tensor] = []
            partial_parity = torch.zeros(n, dtype=torch.long)
            for _ in range(k - 1):
                idx = torch.randint(n_images, (n,), generator=rng)
                indices.append(idx)
                partial_parity = (partial_parity + digits[idx]) % 2
            needed = (target_parity - partial_parity) % 2
            last_idx = torch.empty(n, dtype=torch.long)
            even_mask = needed == 0
            odd_mask = ~even_mask
            n_even = int(even_mask.sum().item())
            n_odd = int(odd_mask.sum().item())
            if n_even:
                last_idx[even_mask] = even_pool[
                    torch.randint(len(even_pool), (n_even,), generator=rng)
                ]
            if n_odd:
                last_idx[odd_mask] = odd_pool[
                    torch.randint(len(odd_pool), (n_odd,), generator=rng)
                ]
            indices.append(last_idx)
            return indices

        idx_even = _sample_with_target(half, 0)
        idx_odd  = _sample_with_target(remainder_count, 1)

        rand_data = torch.cat(
            [torch.cat([images[idx_even[j]], images[idx_odd[j]]], dim=0) for j in range(k)],
            dim=1,
        )  # (n_remaining, k*784)
        rand_labels = torch.cat([
            torch.zeros(half, 1, dtype=torch.float32),
            torch.ones(remainder_count, 1, dtype=torch.float32),
        ])

        data = torch.cat([coverage_data, rand_data], dim=0)
        labels = torch.cat([coverage_labels, rand_labels], dim=0)
    else:
        # n_samples ≤ n_coverage: truncate coverage portion
        data = coverage_data[:n_samples]
        labels = coverage_labels[:n_samples]

    # Shuffle phases together
    shuffle = torch.randperm(data.size(0), generator=rng)
    return data[shuffle], labels[shuffle]


def make_mnist_parity_splits(
    n_train: int = 50_000,
    n_val: int = 10_000,
    n_test: int = 10_000,
    k: int = 2,
    root: str = "data",
    seed: int = 0,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Generate train / validation / test splits for the MNIST parity problem.

    Training and validation samples are drawn from the MNIST training set
    (60 000 images) using different seeds to avoid overlap in expectation.
    Test samples are drawn from the MNIST test set (10 000 images).

    Parameters
    ----------
    n_train : number of training samples.
    n_val : number of validation samples.
    n_test : number of test samples.
    k : number of digit images per sample (default 2).
    root : directory for downloading / caching MNIST files.
    seed : base RNG seed; validation uses seed+1, test uses seed+2.

    Returns
    -------
    (train_data, train_labels), (val_data, val_labels), (test_data, test_labels)
    Each data tensor has shape (n, k*784), each labels tensor shape (n, 1).
    """
    train = make_mnist_parity_dataset(n_train, k=k, train=True,  root=root, seed=seed)
    val   = make_mnist_parity_dataset(n_val,   k=k, train=True,  root=root, seed=seed + 1)
    test  = make_mnist_parity_dataset(n_test,  k=k, train=False, root=root, seed=seed + 2)
    return train, val, test
