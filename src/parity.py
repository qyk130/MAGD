"""N-bit parity dataset generation (thesis §3.4.3, §3.6.3).

Generates all 2^n binary input patterns and their parity labels.
Parity = XOR of all input bits.
"""

from __future__ import annotations

import torch


def make_parity_dataset(n_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the full n-bit parity dataset.

    Parameters
    ----------
    n_bits : number of input bits (8, 10, or 12 in thesis experiments).

    Returns
    -------
    data   : Tensor of shape (2^n, n_bits), float32, values in {0, 1}.
    labels : Tensor of shape (2^n, 1), float32, values in {0, 1}.
    """
    n_samples = 2 ** n_bits
    # Generate all binary patterns: 0 to 2^n - 1
    data = torch.zeros(n_samples, n_bits, dtype=torch.float32)
    for i in range(n_samples):
        for bit in range(n_bits):
            data[i, bit] = float((i >> bit) & 1)

    # Parity = XOR of all bits = sum mod 2
    labels = data.sum(dim=1, keepdim=True).fmod(2.0)

    return data, labels
