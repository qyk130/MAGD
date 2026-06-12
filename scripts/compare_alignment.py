"""Compare neuron-similarity vs Re-Basin alignment for crossover on MNIST.

Loads pre-trained networks (from train_mnist_pair.py) and measures crossover
quality under each alignment method, with rollout recovery using adaptive LR.

For each method:
  1. Align the donor to the parent
  2. Build neuron proximity graph → Leiden FOS
  3. Run ROEM (crossover → rollout → fine-tune) with adaptive LR
  4. Report recovery and final fitness
"""

from __future__ import annotations

import time

import torch

from src.community_detection import build_fos_from_neuron_graph
from src.mnist import make_mnist_splits
from src.network import FeedForwardNet
from src.neuron_similarity import activation_similarity_rearrange, rebasin_rearrange
from src.roem import roem, ROEMConfig
from src.weight_proximity import build_neuron_graph


def _print(*args, **kwargs):
    print(*args, **kwargs, flush=True)


@torch.no_grad()
def evaluate(
    net: FeedForwardNet, data: torch.Tensor, labels: torch.Tensor
) -> tuple[float, float]:
    device = next(net.parameters()).device
    data, labels = data.to(device), labels.to(device)
    preds = net(data)
    mse = ((preds - labels) ** 2).mean().item()
    acc = net.accuracy(data, labels)
    return mse, acc


def load_net(path: str, arch: list[int], device: torch.device) -> FeedForwardNet:
    net = FeedForwardNet(arch).to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    net.eval()
    return net


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print(f"device: {device}\n")

    # Load MNIST
    (train_data, train_labels), (val_data, val_labels), (test_data, test_labels) = make_mnist_splits()
    train_data, train_labels = train_data.to(device), train_labels.to(device)
    val_data, val_labels = val_data.to(device), val_labels.to(device)
    test_data, test_labels = test_data.to(device), test_labels.to(device)

    arch = [784, 100, 100, 10]

    # Load pre-trained networks
    net_a = load_net("data/mnist_net_a.pt", arch, device)
    net_b = load_net("data/mnist_net_b.pt", arch, device)

    def _report(label: str, net: FeedForwardNet) -> None:
        tr_mse, tr_acc = evaluate(net, train_data, train_labels)
        v_mse, v_acc = evaluate(net, val_data, val_labels)
        te_mse, te_acc = evaluate(net, test_data, test_labels)
        _print(f"{label}  train MSE={tr_mse:.6f} acc={tr_acc:.4f}"
               f"  val MSE={v_mse:.6f} acc={v_acc:.4f}"
               f"  test MSE={te_mse:.6f} acc={te_acc:.4f}")

    _report("Network A", net_a)
    _report("Network B", net_b)

    # ROEM config for MNIST (from experiment.py auto-tune)
    roem_cfg = ROEMConfig(
        rollout_epochs=5,
        rollout_lr=0.2,
        finetune_epochs=50,
        finetune_lr=0.01,
        batch_size=1024,
        adaptive_lr=False,
        lr_min=0.001,
    )

    # ── Crossover comparison ─────────────────────────────────────────
    for parent, donor, p_name, d_name in [
        (net_a, net_b, "A", "B"),
        (net_b, net_a, "B", "A"),
    ]:
        _print(f"\n{'=' * 64}")
        _print(f"Parent={p_name}  Donor={d_name}")
        _print(f"{'=' * 64}")

        p_mse, p_acc = evaluate(parent, val_data, val_labels)
        _report(f"  parent  ", parent)

        for method in ("none", "neuron_similarity", "rebasin"):
            _print(f"\n  ── {method} {'─' * (50 - len(method))}")

            # Reset adaptive LR for each method (fresh start)
            cfg = ROEMConfig(
                rollout_epochs=roem_cfg.rollout_epochs,
                rollout_lr=roem_cfg.rollout_lr,
                finetune_epochs=roem_cfg.finetune_epochs,
                finetune_lr=roem_cfg.finetune_lr,
                batch_size=roem_cfg.batch_size,
                adaptive_lr=roem_cfg.adaptive_lr,
                lr_min=roem_cfg.lr_min,
            )

            # 1. Align
            t0 = time.time()
            if method == "neuron_similarity":
                sign_data = train_data[:]
                signs_p = parent.get_activation_signs(sign_data)
                signs_d = donor.get_activation_signs(sign_data)
                aligned = activation_similarity_rearrange(
                    parent, donor, signs_p, signs_d,
                )
            elif method == "rebasin":
                aligned = rebasin_rearrange(parent, donor)
            else:
                aligned = donor.clone()
            dt = time.time() - t0
            _print(f"  align time     : {dt:.2f}s")

            # Weight L2 distance
            w_dist = (parent.get_weights() - aligned.get_weights()).norm().item()
            _print(f"  weight L2 dist : {w_dist:.2f}")

            # 2. Proximity graph → FOS
            graph, w_avg = build_neuron_graph(parent, aligned)
            fos, _q = build_fos_from_neuron_graph(
                graph, arch, leiden_resolution=1.05, w_avg=w_avg,
            )
            fos_sizes = [len(f) for f in fos]
            _print(f"  FOS elements   : {len(fos)}  sizes={fos_sizes}")

            # 3. Run ROEM
            t0 = time.time()
            result = roem(
                parent, aligned, fos,
                train_data, train_labels, cfg,
                val_data=val_data, val_labels=val_labels,
            )
            dt = time.time() - t0

            accepted = result.offspring is not parent

            _print(f"  ROEM time      : {dt:.2f}s")
            _print(f"  rollout MSE    : {result.rollout_fitness:.6f}"
                   f"  (Δ={result.rollout_fitness - p_mse:+.6f})")
            _report(f"  offspring", result.offspring)
            _print(f"  recovered      : {result.n_improved}/{result.n_fos_tried}")
            _print(f"  accepted       : {'YES' if accepted else 'no'}")
            _print(f"  final LRs      : rollout={result.rollout_lr:.5f}"
                   f"  finetune={result.finetune_lr:.5f}")


if __name__ == "__main__":
    main()
