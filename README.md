# DP-SGD Continual Learning

Experiments studying the interaction between **Differentially Private SGD (DP-SGD)** and **catastrophic forgetting** in continual learning. Uses Split-MNIST with a shared-backbone MLP and 4 targeted experiments.

## Overview

A 5-task Split-MNIST benchmark where each task is binary classification on a disjoint pair of MNIST digits (0/1, 2/3, 4/5, 6/7, 8/9). The model is an MLP with a shared backbone (784→400→400) and per-task output heads.

Three training modes are compared throughout:
- **SGD** — standard stochastic gradient descent
- **Clipped SGD** — gradient clipping without noise
- **DP-SGD** — differentially private SGD via [Opacus](https://opacus.ai/)

## Experiments

| # | Name | What it measures |
|---|------|-----------------|
| 1 | Stability Gap | Task 1 accuracy while training on Task 2 (transient forgetting) |
| 2 | Sharpness | Loss surface along the linear path θ_task1 → θ_task2 |
| 3 | Representation Invariance | Linear probe accuracy on Task 2 after freezing backbone |
| 4 | Forgetting Budget | Cumulative Task 1 forgetting across all 5 tasks, sweeping clipping norm C and noise σ |

## Requirements

```
torch
torchvision
opacus
matplotlib
numpy
tqdm
```

Install with:
```bash
pip install torch torchvision opacus matplotlib numpy tqdm
```

## Usage

```bash
# Run all 4 experiments
bash run_experiments.sh

# Run a single experiment
bash run_experiments.sh --exp 1

# Run a subset
bash run_experiments.sh --exp 1,3
```

Or run directly from Python:
```bash
python run_all.py
```

## Output

Results are written to `./results/`:

| File | Description |
|------|-------------|
| `stability_gap.png` | Task 1 accuracy curve during Task 2 training |
| `exp1_stability_gap.json` | Numerical results for Exp 1 |
| `sharpness.png` | Loss interpolation plot |
| `exp2_sharpness.json` | Loss values along interpolation path |
| `exp3_linear_probe.json` | Linear probe accuracies |
| `forgetting_budget.png` | Forgetting vs. C and σ grid |
| `exp4_forgetting_budget.json` | Full forgetting curves |

## Project Structure

```
dp-cl/
├── data.py          # Split-MNIST dataloader
├── model.py         # MLP with shared backbone + per-task heads
├── train.py         # SGD, Clipped SGD, and DP-SGD training loops
├── experiments.py   # One function per experiment (exp1–exp4)
├── run_experiments.sh  # Shell runner with --exp filter
├── run_all.py       # Python entry point
└── results/         # Generated plots and JSON (created at runtime)
```

## Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 0.01 |
| Max gradient norm (C) | 1.0 (default) |
| Noise multiplier (σ) | 1.0 (default) |
| Delta (δ) | 1e-5 |
| Batch size | 256 |
| Epochs per task | 5 |
| Seed | 42 |

Experiment 4 sweeps `C ∈ {0.1, 0.5, 1.0, 2.0}` and `σ ∈ {0.0, 0.5, 1.0}`.