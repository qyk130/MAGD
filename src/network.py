"""Feedforward neural network for MAGD.

Wraps a PyTorch nn.Module with the interface required by the
modularity-based linkage EA (thesis §3.3, §3.6).

Architecture: configurable layer sizes, ReLU hidden activations,
sigmoid output. Weight init: Gaussian(0, 1).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTIVATIONS = {
    "relu": F.relu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "leaky_relu": F.leaky_relu,
    "elu": F.elu,
}


class FeedForwardNet(nn.Module):
    """Fixed-topology feedforward neural network.

    Parameters
    ----------
    layer_sizes : sequence of int
        Number of neurons per layer including input and output.
        E.g. [8, 8, 8, 8, 1] for 8-bit parity.
    """

    def __init__(self, layer_sizes: Sequence[int], *, init: str = "normal", loss: str = "mse", dropout: float = 0.0, activation: str = "relu", _skip_init: bool = False) -> None:
        super().__init__()
        assert len(layer_sizes) >= 2, "Need at least input and output layers"
        assert loss in ("mse", "ce", "bce"), f"loss must be 'mse', 'ce', or 'bce', got '{loss}'"
        assert activation in _ACTIVATIONS, f"activation must be one of {list(_ACTIVATIONS)}, got '{activation}'"
        self.layer_sizes: list[int] = list(layer_sizes)
        self.loss_type: str = loss  # "mse" = sigmoid+MSE, "ce" = logits+CrossEntropy, "bce" = logits+BCEWithLogits
        self.activation: str = activation
        self.dropout_rate: float = dropout  # standard dropout rate (0 = disabled)
        # Build linear layers
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1], bias=True)
            self.layers.append(layer)
        # Neuron group dropout (disabled by default)
        self._dropout_n_groups: int = 0
        self._dropout_n_drop: int = 1   # groups to freeze per epoch
        self._dropout_groups: list[torch.Tensor] = []   # per hidden layer: neuron → group
        self._dropout_masks: list[torch.Tensor | None] = []  # per hidden layer: binary mask
        # Eval chunk size: None = try full pass; set to eval_batch_size on first OOM
        self.eval_batch_size: int = 2048  # overridden by create_population
        self._eval_chunk_size: int | None = None
        if not _skip_init:
            self._init_weights(init)

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------
    def _init_weights(self, init: str = "normal") -> None:
        if init == "kaiming":
            for layer in self.layers:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        else:
            # Gaussian(0, 1) — thesis §3.6.3
            for layer in self.layers:
                nn.init.normal_(layer.weight, mean=0.0, std=1.0)
                if layer.bias is not None:
                    nn.init.normal_(layer.bias, mean=0.0, std=1.0)

    # ------------------------------------------------------------------
    # Neuron group dropout
    # ------------------------------------------------------------------
    def setup_neuron_dropout(self, n_groups: int, n_drop: int = 1, seed: int | None = None) -> None:
        """Pre-assign hidden neurons to fixed groups for deterministic group dropout.

        At each training epoch, ``n_drop`` randomly chosen groups per layer are
        zeroed out and active neurons are rescaled by
        ``n_groups / (n_groups - n_drop)``.

        Parameters
        ----------
        n_groups : number of groups per hidden layer.  0 or 1 disables dropout.
        n_drop : groups to freeze per epoch.  Must be < n_groups.
        seed : optional seed for reproducible group assignment.
        """
        if n_groups <= 1:
            self._dropout_n_groups = 0
            self._dropout_n_drop = 1
            self._dropout_groups = []
            self._dropout_masks = []
            return

        self._dropout_n_groups = n_groups
        self._dropout_n_drop = n_drop
        self._dropout_groups = []
        self._dropout_masks = [None] * (len(self.layers) - 1)

        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(seed)

        for i in range(len(self.layers) - 1):  # hidden layers only
            n_neurons = self.layer_sizes[i + 1]
            assignments = torch.zeros(n_neurons, dtype=torch.long)
            perm = torch.randperm(n_neurons, generator=rng)
            for g in range(n_groups):
                start = g * n_neurons // n_groups
                end = (g + 1) * n_neurons // n_groups
                assignments[perm[start:end]] = g
            self._dropout_groups.append(assignments)

    def advance_dropout(self, n_drop: int | None = None) -> None:
        """Randomly select groups to drop per hidden layer for this epoch.

        Parameters
        ----------
        n_drop : number of groups to freeze (zero out) per layer.
                 None = use the value from setup_neuron_dropout.
        """
        if self._dropout_n_groups == 0:
            return
        if n_drop is None:
            n_drop = self._dropout_n_drop
        assert 0 < n_drop < self._dropout_n_groups, (
            f"n_drop={n_drop} must be in [1, {self._dropout_n_groups - 1}]"
        )
        device = next(self.parameters()).device
        scale = self._dropout_n_groups / (self._dropout_n_groups - n_drop)
        for i, groups in enumerate(self._dropout_groups):
            drop_ids = torch.randperm(self._dropout_n_groups)[:n_drop]
            mask = ~torch.isin(groups, drop_ids)
            self._dropout_masks[i] = (mask.float().to(device), scale)

    # ------------------------------------------------------------------
    # Effective Model Pruning (EMP)
    # ------------------------------------------------------------------
    def prune_emp(self) -> dict[int, tuple[int, int]]:
        """Prune each layer using the inverse Simpson index (N_eff).

        For each layer, weight magnitudes are normalized to proportions,
        the inverse Simpson index determines how many "effective" weights
        exist, and only the top N_eff weights are kept (rest zeroed).

        Returns dict mapping layer index → (N_eff, total_weights).
        """
        info: dict[int, tuple[int, int]] = {}
        for li, layer in enumerate(self.layers):
            w = layer.weight.data
            flat = w.flatten().abs()
            if layer.bias is not None:
                flat = torch.cat([flat, layer.bias.data.abs()])
            total = flat.numel()

            # Normalize to proportions
            s = flat.sum()
            if s < 1e-12:
                info[li] = (total, total)
                continue
            omega = flat / s

            # Inverse Simpson index
            n_eff = int(1.0 / (omega * omega).sum().item())
            n_eff = max(1, min(n_eff, total))

            # Find the threshold: keep top n_eff by magnitude
            threshold = flat.topk(n_eff).values[-1]

            # Zero out weights below threshold
            mask = w.abs() >= threshold
            layer.weight.data *= mask.float()
            if layer.bias is not None:
                bias_mask = layer.bias.data.abs() >= threshold
                layer.bias.data *= bias_mask.float()

            info[li] = (n_eff, total)
        return info

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape (batch, layer_sizes[0])

        Returns
        -------
        Tensor of shape (batch, layer_sizes[-1]).
        Sigmoid output for loss="mse"; raw logits for loss="ce" and "bce".
        """
        act = _ACTIVATIONS[self.activation]
        has_group_dropout = self.training and self._dropout_n_groups > 0
        for i, layer in enumerate(self.layers[:-1]):
            x = act(layer(x))
            if self.dropout_rate > 0.0:
                x = F.dropout(x, p=self.dropout_rate, training=self.training)
            if has_group_dropout and self._dropout_masks[i] is not None:
                mask, scale = self._dropout_masks[i]
                x = x * mask * scale
        x = self.layers[-1](x)
        if self.loss_type == "mse":
            x = torch.sigmoid(x)
        # "ce" and "bce" return raw logits; loss functions apply softmax/sigmoid internally
        return x

    # ------------------------------------------------------------------
    # Flat weight vector interface
    # ------------------------------------------------------------------
    @property
    def num_weights(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_weights(self) -> torch.Tensor:
        """Return all parameters as a single flat 1-D tensor (detached copy)."""
        return torch.cat([p.data.detach().clone().flatten() for p in self.parameters()])

    def set_weights(self, flat: torch.Tensor) -> None:
        """Load parameters from a flat 1-D tensor.

        Parameters
        ----------
        flat : Tensor of shape (num_weights,)
        """
        assert flat.numel() == self.num_weights, (
            f"Expected {self.num_weights} values, got {flat.numel()}"
        )
        offset = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(flat[offset : offset + n].view_as(p).clamp(-1e4, 1e4))
            offset += n

    # ------------------------------------------------------------------
    # Activation values — needed by neuron similarity (Algorithm 3.4)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def get_activation_values(
        self, inputs: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        """Run a forward pass and return hidden-layer activations.

        Parameters
        ----------
        inputs : Tensor of shape (batch, layer_sizes[0])

        Returns
        -------
        dict mapping hidden layer index (1-based, matching thesis convention)
        to activation tensor of shape (batch, N_l).
        Layer indices: 1 .. len(layer_sizes)-2 (hidden layers only).
        """
        act = _ACTIVATIONS[self.activation]
        activations: dict[int, torch.Tensor] = {}
        x = inputs
        for i, layer in enumerate(self.layers[:-1]):
            x = act(layer(x))
            # Hidden layer l corresponds to layer_sizes index i+1
            # detach only (no clone needed — x is reassigned each iteration,
            # keeping the old tensor alive via the dict reference)
            activations[i + 1] = x.detach()
        # Output layer is not included (not used by neuron similarity)
        return activations

    @torch.no_grad()
    def get_activation_signs(
        self, inputs: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        """Run a forward pass and return activation signs (>0) as bool tensors.

        Same as get_activation_values but stores only the sign bit (post-ReLU
        active or not).  Reduces memory from float32 to bool per element and
        enables Hamming-distance matching via matrix multiply instead of an
        O(batch * M * M) intermediate tensor.

        Returns
        -------
        dict mapping hidden layer index (1-based) to bool tensor (batch, N_l).
        """
        act = _ACTIVATIONS[self.activation]
        signs: dict[int, torch.Tensor] = {}
        x = inputs
        for i, layer in enumerate(self.layers[:-1]):
            x = act(layer(x))
            signs[i + 1] = (x > 0).detach().cpu()
        return signs

    # ------------------------------------------------------------------
    # Deep copy — fast, device-preserving, RNG-safe
    # ------------------------------------------------------------------
    def clone(self) -> FeedForwardNet:
        """Return an independent deep copy of this network.

        Uses ``device='meta'`` to avoid consuming RNG state (unlike
        ``copy.deepcopy`` the linear layer constructors are bypassed).
        """
        new = FeedForwardNet.__new__(FeedForwardNet)
        nn.Module.__init__(new)
        new.layer_sizes = list(self.layer_sizes)
        new.loss_type = self.loss_type
        new.activation = self.activation
        new.dropout_rate = self.dropout_rate
        new.layers = nn.ModuleList()
        for layer in self.layers:
            nl = nn.Linear(
                layer.in_features, layer.out_features,
                bias=layer.bias is not None, device="meta",
            )
            nl.weight = nn.Parameter(layer.weight.data.clone())
            if layer.bias is not None:
                nl.bias = nn.Parameter(layer.bias.data.clone())
            new.layers.append(nl)
        # Copy dropout config (group assignments shared, masks are ephemeral)
        new._dropout_n_groups = self._dropout_n_groups
        new._dropout_n_drop = self._dropout_n_drop
        new._dropout_groups = list(self._dropout_groups)
        new._dropout_masks = [None] * len(self._dropout_groups)
        new.eval_batch_size = self.eval_batch_size
        new._eval_chunk_size = self._eval_chunk_size
        return new

    # ------------------------------------------------------------------
    # Weight-sum property (for donor normalisation, thesis §3.3)
    # w1 ← (sum(w0) / sum(w1)) * w1 — sum of absolute values
    # ------------------------------------------------------------------
    def weight_abs_sum(self) -> float:
        """Sum of absolute values of all parameters."""
        return sum(p.data.abs().sum().item() for p in self.parameters())

    # ------------------------------------------------------------------
    # Fitness evaluation
    # ------------------------------------------------------------------
    def get_loss_fn(self) -> nn.Module:
        """Return the appropriate loss function for this network."""
        if self.loss_type == "ce":
            return nn.CrossEntropyLoss()
        if self.loss_type == "bce":
            return nn.BCEWithLogitsLoss()
        return nn.MSELoss()

    @torch.no_grad()
    def _eval_chunked(
        self, data: torch.Tensor, labels: torch.Tensor, chunk_size: int
    ) -> tuple[float, float]:
        """Evaluate loss and accuracy in chunks (OOM fallback).

        Returns
        -------
        (loss, accuracy) both as Python floats.
        """
        loss_fn = self.get_loss_fn()
        n = data.size(0)
        total_loss = 0.0
        total_correct = 0.0
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            preds = self.forward(data[start:end])
            y = labels[start:end]
            total_loss += loss_fn(preds, y).item() * (end - start)
            if labels.shape[1] > 1:
                total_correct += (preds.argmax(dim=1) == y.argmax(dim=1)).sum().item()
            elif self.loss_type == "bce":
                total_correct += ((preds >= 0).float() == y).all(dim=1).sum().item()
            else:
                total_correct += ((preds >= 0.5).float() == y).all(dim=1).sum().item()
        return total_loss / n, total_correct / n

    @torch.no_grad()
    def evaluate(self, data: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute loss on the full dataset.

        Parameters
        ----------
        data : Tensor (N, input_dim)
        labels : Tensor (N, output_dim)

        Returns
        -------
        Loss as a Python float (MSE or cross-entropy depending on loss_type).
        """
        if self._eval_chunk_size is None:
            try:
                preds = self.forward(data)
                return self.get_loss_fn()(preds, labels).item()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._eval_chunk_size = self.eval_batch_size
        loss, _ = self._eval_chunked(data, labels, self._eval_chunk_size)
        return loss

    @torch.no_grad()
    def accuracy(self, data: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute classification accuracy (thesis §3.4.4).

        For binary (output_dim == 1): threshold output >= 0.5 → 1.
        For multi-class (output_dim > 1): compare argmax of predictions
        vs argmax of one-hot labels.

        Parameters
        ----------
        data : Tensor (N, input_dim)
        labels : Tensor (N, output_dim), values in {0, 1}.

        Returns
        -------
        Fraction of correct predictions as a Python float.
        """
        if self._eval_chunk_size is None:
            try:
                preds = self.forward(data)
                if labels.shape[1] > 1:
                    return (preds.argmax(dim=1) == labels.argmax(dim=1)).float().mean().item()
                elif self.loss_type == "bce":
                    return ((preds >= 0).float() == labels).all(dim=1).float().mean().item()
                else:
                    return ((preds >= 0.5).float() == labels).all(dim=1).float().mean().item()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._eval_chunk_size = self.eval_batch_size
        _, acc = self._eval_chunked(data, labels, self._eval_chunk_size)
        return acc

    @torch.no_grad()
    def fitness(self, data: torch.Tensor, labels: torch.Tensor, metric: str = "neg_loss") -> float:
        """Compute EA fitness (higher is always better).

        Parameters
        ----------
        metric : ``"neg_loss"`` (default) — negative loss, or ``"accuracy"``.
        """
        if metric == "accuracy":
            return self.accuracy(data, labels)
        return -self.evaluate(data, labels)

    # ------------------------------------------------------------------
    # SGD training
    # ------------------------------------------------------------------
    def train_sgd(
        self,
        data: torch.Tensor,
        labels: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float = 0.0,
    ) -> int:
        """Train with vanilla SGD for a fixed number of epochs.

        Parameters
        ----------
        data : Tensor (N, input_dim)
        labels : Tensor (N, output_dim)
        epochs : number of full passes over the dataset
        lr : learning rate
        batch_size : mini-batch size
        weight_decay : L2 regularization coefficient

        Returns
        -------
        Number of evaluations consumed (= epochs, each a full dataset pass).
        """
        self.train()
        optimizer = torch.optim.SGD(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = self.get_loss_fn()
        n = data.size(0)
        device = data.device
        use_amp = device.type == "cuda"
        evaluations = 0

        for _ in range(epochs):
            self.advance_dropout()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                batch_x = data[idx]
                batch_y = labels[idx]
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    preds = self.forward(batch_x)
                    loss = loss_fn(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()
            evaluations += 1  # one full dataset pass completed

        self.eval()
        return evaluations
