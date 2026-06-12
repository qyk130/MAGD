"""Train two MNIST networks with Adam and save checkpoints."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.mnist import make_mnist_splits
from src.network import FeedForwardNet


def kaiming_init(net: FeedForwardNet) -> None:
    for layer in net.layers:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def train_adam(
    net: FeedForwardNet,
    data: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = 10_000,
    lr: float = 1e-3,
    batch_size: int = 1024,
) -> None:
    net.train()
    device = next(net.parameters()).device
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = data.size(0)
    use_amp = device.type == "cuda"

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(net(data[idx]), labels[idx])
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 2000 == 0:
            with torch.no_grad():
                mse = loss_fn(net(data), labels).item()
                acc = net.accuracy(data, labels)
            print(f"  epoch {epoch+1:5d}  MSE={mse:.6f}  acc={acc:.4f}",
                  flush=True)

    net.eval()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\n", flush=True)

    (train_data, train_labels), _, _ = make_mnist_splits()
    train_data, train_labels = train_data.to(device), train_labels.to(device)

    arch = [784, 100, 100, 10]

    for name, seed in [("A", 42), ("B", 123)]:
        print(f"Training network {name} (seed={seed}) …", flush=True)
        torch.manual_seed(seed)
        net = FeedForwardNet(arch).to(device)
        kaiming_init(net)
        train_adam(net, train_data, train_labels, epochs=10_000)

        path = f"data/mnist_net_{name.lower()}.pt"
        torch.save(net.state_dict(), path)
        print(f"  saved → {path}\n", flush=True)


if __name__ == "__main__":
    main()
