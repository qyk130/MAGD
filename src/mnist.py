"""MNIST dataset loading for MAGD experiments.

Loads MNIST handwritten digit classification dataset,
flattens images to 784-d vectors, normalizes to [0, 1],
and one-hot encodes labels for MSE loss with sigmoid output.
"""

from __future__ import annotations

import torch


def make_mnist_dataset(
    train: bool = True,
    root: str = "data",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load MNIST dataset as flat tensors.

    Parameters
    ----------
    train : if True, load training set (60 000), else test set (10 000).
    root : directory for downloading / caching MNIST files.

    Returns
    -------
    data   : Tensor of shape (N, 784), float32, values in [0, 1].
    labels : Tensor of shape (N, 10), float32, one-hot encoded.
    """
    from torchvision import datasets

    mnist = datasets.MNIST(root, train=train, download=True)

    # Extract raw tensors before discarding the dataset object
    raw_data = mnist.data
    raw_targets = mnist.targets
    del mnist  # free torchvision's internal copies (~350 MB)

    # Flatten 28x28 -> 784, normalise to [0, 1]
    data = raw_data.float().view(-1, 784) / 255.0  # (N, 784)
    del raw_data

    # One-hot encode labels
    n_samples = len(raw_targets)
    labels = torch.zeros(n_samples, 10, dtype=torch.float32)
    labels.scatter_(1, raw_targets.unsqueeze(1).long(), 1.0)  # (N, 10)
    del raw_targets

    return data, labels


def make_mnist_splits(
    root: str = "data",
    val_size: int = 10_000,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Load MNIST with train/validation/test split.

    Splits the 60K training set into (60K - val_size) train + val_size val.
    The 10K test set is returned separately.

    Returns
    -------
    (train_data, train_labels), (val_data, val_labels), (test_data, test_labels)
    """
    full_data, full_labels = make_mnist_dataset(train=True, root=root)
    test_data, test_labels = make_mnist_dataset(train=False, root=root)

    n = full_data.size(0)
    train_data = full_data[: n - val_size]
    train_labels = full_labels[: n - val_size]
    val_data = full_data[n - val_size :]
    val_labels = full_labels[n - val_size :]

    return (train_data, train_labels), (val_data, val_labels), (test_data, test_labels)
