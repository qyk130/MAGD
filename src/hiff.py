"""HIFF (Hierarchical If-and-Only-If) dataset for MAGD.

Watson, Hornby & Pollack (1998): "Modeling Building-Block Interdependency."
Binary strings of length L = 2^K.  A block of size s contributes s to the
score iff all its bits are identical (all-0 or all-1); single bits always
contribute 1.  Total max score = L * (log2(L) + 1).  Exactly two optima:
the all-zeros and all-ones strings.

The learning task: given a binary input vector, predict the normalised HIFF
score (a continuous regression target in [0, 1]).
"""

from __future__ import annotations

import torch


def hiff_score(x: torch.Tensor) -> torch.Tensor:
    """Compute normalised HIFF score for a batch of binary strings.

    Parameters
    ----------
    x : (N, L) float tensor of binary values in {0, 1}.
        L must be a positive power of 2.

    Returns
    -------
    (N,) float tensor of normalised scores in [0, 1].
    Score 1.0 is achieved only by the all-zeros and all-ones strings.
    """
    N, L = x.shape
    assert L > 0 and (L & (L - 1)) == 0, f"L must be a power of 2, got {L}"
    K = L.bit_length() - 1          # log2(L)
    max_score = float(L * (K + 1))

    xi = x.long()

    # Level 0: every individual bit contributes 1 (trivially uniform).
    score = torch.full((N,), float(L), dtype=torch.float32, device=x.device)

    # Levels 1..K: blocks of increasing size.
    block_size = 2
    while block_size <= L:
        n_blocks = L // block_size
        blocks = xi.view(N, n_blocks, block_size)           # (N, B, S)
        uniform = (blocks == blocks[..., 0:1]).all(dim=-1)  # (N, B) bool
        score += uniform.float().sum(dim=-1) * block_size
        block_size *= 2

    return score / max_score


def make_hiff_dataset(
    n_bits: int,
    n_samples: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a HIFF regression dataset.

    For n_bits <= 16: enumerates all 2^n_bits binary inputs.
    For n_bits > 16: samples *n_samples* inputs uniformly at random.

    Parameters
    ----------
    n_bits : string length; must be a positive power of 2.
    n_samples : random-sample count when n_bits > 16.
                Defaults to min(2^17, 2^n_bits).

    Returns
    -------
    data   : (N, n_bits) float32 tensor of binary inputs.
    labels : (N, 1) float32 tensor of normalised HIFF scores in [0, 1].
    """
    assert n_bits > 0 and (n_bits & (n_bits - 1)) == 0, \
        f"n_bits must be a power of 2, got {n_bits}"

    if n_bits <= 16:
        N = 1 << n_bits
        indices = torch.arange(N, dtype=torch.int32)
        bits    = torch.arange(n_bits, dtype=torch.int32)
        data = ((indices.unsqueeze(1) >> bits.unsqueeze(0)) & 1).float()
    else:
        if n_samples is None:
            n_samples = min(1 << 17, 1 << n_bits)
        data = torch.randint(0, 2, (n_samples, n_bits), dtype=torch.float32)

    labels = hiff_score(data).unsqueeze(1)  # (N, 1)
    return data, labels
