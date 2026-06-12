"""Tests for parity dataset generation."""

import torch
import pytest

from src.parity import make_parity_dataset


class TestMakeParityDataset:
    """Test n-bit parity dataset generation."""

    def test_2bit_shape(self):
        data, labels = make_parity_dataset(2)
        assert data.shape == (4, 2)
        assert labels.shape == (4, 1)

    def test_2bit_values(self):
        data, labels = make_parity_dataset(2)
        # 2-bit parity: 00→0, 01→1, 10→1, 11→0
        # Rows are ordered 0,1,2,3 = 00,01,10,11
        expected_labels = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
        assert torch.equal(labels, expected_labels)

    def test_3bit_parity(self):
        data, labels = make_parity_dataset(3)
        assert data.shape == (8, 3)
        assert labels.shape == (8, 1)
        # Verify each row
        for i in range(8):
            bits = data[i]
            parity = bits.sum().item() % 2
            assert labels[i, 0].item() == parity

    def test_8bit_size(self):
        data, labels = make_parity_dataset(8)
        assert data.shape == (256, 8)
        assert labels.shape == (256, 1)

    def test_10bit_size(self):
        data, labels = make_parity_dataset(10)
        assert data.shape == (1024, 10)
        assert labels.shape == (1024, 1)

    def test_12bit_size(self):
        data, labels = make_parity_dataset(12)
        assert data.shape == (4096, 12)
        assert labels.shape == (4096, 1)

    def test_dtype_float32(self):
        data, labels = make_parity_dataset(4)
        assert data.dtype == torch.float32
        assert labels.dtype == torch.float32

    def test_binary_inputs(self):
        data, _ = make_parity_dataset(5)
        # All values should be 0.0 or 1.0
        assert ((data == 0.0) | (data == 1.0)).all()

    def test_binary_labels(self):
        _, labels = make_parity_dataset(5)
        assert ((labels == 0.0) | (labels == 1.0)).all()

    def test_balanced_labels(self):
        """Parity should produce exactly 50% zeros and 50% ones."""
        _, labels = make_parity_dataset(6)
        n = labels.shape[0]
        assert labels.sum().item() == n / 2

    def test_unique_rows(self):
        """All input patterns should be unique."""
        data, _ = make_parity_dataset(8)
        unique = torch.unique(data, dim=0)
        assert unique.shape[0] == 256

    def test_1bit(self):
        data, labels = make_parity_dataset(1)
        assert data.shape == (2, 1)
        assert labels[0, 0].item() == 0.0  # input 0 → parity 0
        assert labels[1, 0].item() == 1.0  # input 1 → parity 1
