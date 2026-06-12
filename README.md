# MAGD — Modularity-based Linkage Model Assisted Gradient Descent

A population-based evolutionary algorithm that discovers a neural network's
modular structure (FOS) via Leiden community detection on a weight-proximity
graph, then uses those modules as crossover masks in a gradient-assisted EA
(ROEM). See `CLAUDE.md` for the algorithm and design notes.

## Setup

Run all commands from the repo root with the `magd` env active.

```bash
conda create -n magd python=3.11 -y
conda activate magd
pip install -r requirements.txt
```

If `conda` isn't on PATH, first run `source ~/miniconda3/etc/profile.d/conda.sh`.

## Run + plot: mnist_parity_3

Parity of 3 concatenated MNIST digits, arch `[3*784,300,300,300,1]`, BCE loss.
MNIST downloads to `data/` on first use (needs internet; GPU recommended).

```bash
# Run all configs for this problem (resumable via --skip-existing)
python run_all.py --problems mnist_parity_3 --device cuda

# Aggregate per-run JSONs and generate plots
python aggregate.py --problems mnist_parity_3
```

Results land in `results/<config>_mnist_parity_3/`; plots
(`loss/accuracy/cosim/...`) in `plots/*_mnist_parity_3.png`, with a summary in
`plots/summary.txt`.
