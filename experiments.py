"""Dataset-agnostic experiment functions, run across all three benchmarks."""
from __future__ import annotations

import copy
import json
import os
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from tqdm import tqdm

from data import get_split_mnist, get_permuted_mnist, get_split_cifar10
from model import make_model, make_conv_model, MLP, ConvNet
from train import evaluate, train_sgd, train_clipped_sgd, train_dpsgd


RESULTS_DIR = "./results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR = 0.01
MAX_GRAD_NORM = 1.0
NOISE_MULTIPLIER = 1.0
DELTA = 1e-5
BATCH_SIZE = 256
SEED = 42


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _save_json(filename: str, data):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  [saved {path}]")


# ---------------------------------------------------------------------------
# Dataset / model configurations
# ---------------------------------------------------------------------------

def _get_configs():
    """Return the three (tag, label, get_loader_fn, model_factory, num_tasks, num_classes) configs."""
    return [
        {
            "tag": "split_mnist",
            "label": "Split-MNIST",
            "get_loader": get_split_mnist,
            "make_model": lambda seed=SEED: make_model(num_tasks=5, num_classes=2, seed=seed),
            "num_tasks": 5,
            "num_classes": 2,
            "head_features": 400,  # backbone output dim
        },
        {
            "tag": "perm_mnist",
            "label": "Permuted-MNIST",
            "get_loader": lambda task_id, train, batch_size=BATCH_SIZE: get_permuted_mnist(
                task_id, train, batch_size=batch_size
            ),
            "make_model": lambda seed=SEED: make_model(num_tasks=10, num_classes=10, seed=seed),
            "num_tasks": 10,
            "num_classes": 10,
            "head_features": 400,
        },
        {
            "tag": "split_cifar10",
            "label": "Split-CIFAR-10",
            "get_loader": get_split_cifar10,
            "make_model": lambda seed=SEED: make_conv_model(num_tasks=5, num_classes=2, seed=seed),
            "num_tasks": 5,
            "num_classes": 2,
            "head_features": 512,  # ConvNet backbone output dim
        },
    ]


# ---------------------------------------------------------------------------
# Experiment 1: Stability Gap
# ---------------------------------------------------------------------------

def _run_exp1(cfg: dict):
    tag   = cfg["tag"]
    label = cfg["label"]
    get_loader  = cfg["get_loader"]
    model_fn    = cfg["make_model"]

    print(f"\n{'='*60}")
    print(f"Experiment 1 [{label}]: Stability Gap Check")
    print("="*60)

    torch.manual_seed(SEED)

    train1 = get_loader(0, train=True,  batch_size=BATCH_SIZE)
    test1  = get_loader(0, train=False, batch_size=512)
    train2 = get_loader(1, train=True,  batch_size=BATCH_SIZE)

    base_model = model_fn(seed=SEED).to(DEVICE)
    print("Pre-training Task 1 (SGD, 5 epochs)…")
    base_model = train_sgd(base_model, train1, task_id=0, epochs=5,
                           lr=LR, device=DEVICE, desc="Task1-pretrain")
    task1_base_acc = evaluate(base_model, test1, task_id=0, device=DEVICE)
    print(f"  Task 1 accuracy before Task 2: {task1_base_acc:.4f}")

    EVAL_EVERY = 10

    def make_callback(records):
        def cb(step, model):
            if step % EVAL_EVERY == 0:
                acc = evaluate(model, test1, task_id=0, device=DEVICE)
                records.append((step, acc))
        return cb

    conditions = {}

    print("\nCondition 1: Standard SGD on Task 2…")
    model_sgd = base_model.clone()
    rec_sgd = []
    train_sgd(model_sgd, train2, task_id=1, epochs=5, lr=LR,
              device=DEVICE, step_callback=make_callback(rec_sgd), desc="SGD-T2")
    conditions["SGD"] = rec_sgd

    print("\nCondition 2: Clipped SGD on Task 2…")
    model_clip = base_model.clone()
    rec_clip = []
    train_clipped_sgd(model_clip, train2, task_id=1, epochs=5, lr=LR,
                      max_norm=MAX_GRAD_NORM, device=DEVICE,
                      step_callback=make_callback(rec_clip), desc="ClipSGD-T2")
    conditions["Clipped SGD"] = rec_clip

    print("\nCondition 3: DP-SGD on Task 2…")
    model_dp = base_model.clone()
    rec_dp = []
    train_dpsgd(model_dp, train2, task_id=1, epochs=5, lr=LR,
                max_grad_norm=MAX_GRAD_NORM, noise_multiplier=NOISE_MULTIPLIER,
                delta=DELTA, device=DEVICE,
                step_callback=make_callback(rec_dp), desc="DP-SGD-T2")
    conditions["DP-SGD"] = rec_dp

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"SGD": "tab:blue", "Clipped SGD": "tab:orange", "DP-SGD": "tab:green"}
    for name, rec in conditions.items():
        if rec:
            steps, accs = zip(*rec)
            ax.plot(steps, accs, label=name, color=colors[name], linewidth=2)

    ax.axhline(task1_base_acc, color="red", linestyle="--", linewidth=1.5,
               label=f"Task 1 acc before Task 2 ({task1_base_acc:.3f})")
    ax.set_xlabel("Gradient step during Task 2 training")
    ax.set_ylabel("Task 1 Test Accuracy")
    ax.set_title(f"Exp 1 [{label}]: Stability Gap — Task 1 acc during Task 2 training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"{tag}_stability_gap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")

    exp1_results = {
        "experiment": "stability_gap",
        "dataset": label,
        "tag": tag,
        "task1_acc_before_task2": task1_base_acc,
        "conditions": {},
    }
    for name, rec in conditions.items():
        if rec:
            final_acc = rec[-1][1]
            drop = task1_base_acc - final_acc
            print(f"  {name}: final Task 1 acc = {final_acc:.4f}  (drop = {drop:.4f})")
            exp1_results["conditions"][name] = {
                "final_task1_acc": final_acc,
                "drop": drop,
                "curve": [(int(s), float(a)) for s, a in rec],
            }
    _save_json(f"{tag}_exp1_stability_gap.json", exp1_results)


# ---------------------------------------------------------------------------
# Experiment 2: Sharpness / Flatness Measurement
# ---------------------------------------------------------------------------

def _run_exp2(cfg: dict):
    tag   = cfg["tag"]
    label = cfg["label"]
    get_loader = cfg["get_loader"]
    model_fn   = cfg["make_model"]

    print(f"\n{'='*60}")
    print(f"Experiment 2 [{label}]: Sharpness / Flatness Measurement")
    print("="*60)

    torch.manual_seed(SEED)

    train1 = get_loader(0, train=True,  batch_size=BATCH_SIZE)
    test1  = get_loader(0, train=False, batch_size=512)
    train2 = get_loader(1, train=True,  batch_size=BATCH_SIZE)

    def get_flat_params(model) -> torch.Tensor:
        return torch.cat([p.detach().cpu().flatten() for p in model.parameters()])

    def set_flat_params(model, flat: torch.Tensor):
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            p.data.copy_(flat[offset:offset + numel].view_as(p).to(p.device))
            offset += numel

    @torch.no_grad()
    def task1_loss_on_loader(model, loader, device) -> float:
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_n = 0
        model.eval()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x, task_id=0), y)
            total_loss += loss.item() * len(y)
            total_n += len(y)
        model.train()
        return total_loss / total_n if total_n > 0 else 0.0

    alphas = np.linspace(0, 1, 21)
    results = {}

    for mode in ("SGD", "DP-SGD"):
        print(f"\n--- {mode} ---")
        m1 = model_fn(seed=SEED).to(DEVICE)
        if mode == "SGD":
            m1 = train_sgd(m1, train1, task_id=0, epochs=5, lr=LR,
                           device=DEVICE, desc=f"{mode}-T1")
        else:
            m1 = train_dpsgd(m1, train1, task_id=0, epochs=5, lr=LR,
                             max_grad_norm=MAX_GRAD_NORM,
                             noise_multiplier=NOISE_MULTIPLIER,
                             delta=DELTA, device=DEVICE, desc=f"{mode}-T1")

        theta1 = get_flat_params(m1)

        m2 = m1.clone().to(DEVICE)
        if mode == "SGD":
            m2 = train_sgd(m2, train2, task_id=1, epochs=5, lr=LR,
                           device=DEVICE, desc=f"{mode}-T2")
        else:
            m2 = train_dpsgd(m2, train2, task_id=1, epochs=5, lr=LR,
                             max_grad_norm=MAX_GRAD_NORM,
                             noise_multiplier=NOISE_MULTIPLIER,
                             delta=DELTA, device=DEVICE, desc=f"{mode}-T2")

        theta2 = get_flat_params(m2)

        probe = m1.clone().to(DEVICE)
        losses = []
        for alpha in tqdm(alphas, desc=f"Interpolating {mode}"):
            theta_interp = (1 - alpha) * theta1 + alpha * theta2
            set_flat_params(probe, theta_interp)
            loss = task1_loss_on_loader(probe, test1, DEVICE)
            losses.append(loss)

        results[mode] = losses
        print(f"  Loss at α=0: {losses[0]:.4f}, α=0.5: {losses[10]:.4f}, α=1: {losses[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(alphas, results["SGD"],    label="SGD",    color="tab:blue",  linewidth=2)
    ax.plot(alphas, results["DP-SGD"], label="DP-SGD", color="tab:green", linewidth=2)
    ax.set_xlabel("Interpolation α  (0 = Task 1 params, 1 = Task 2 params)")
    ax.set_ylabel("Task 1 Test Loss")
    ax.set_title(f"Exp 2 [{label}]: Loss Surface Sharpness along θ_task1 → θ_task2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"{tag}_sharpness.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")

    _save_json(f"{tag}_exp2_sharpness.json", {
        "experiment": "sharpness",
        "dataset": label,
        "tag": tag,
        "alphas": alphas.tolist(),
        "SGD":    [float(v) for v in results["SGD"]],
        "DP-SGD": [float(v) for v in results["DP-SGD"]],
    })


# ---------------------------------------------------------------------------
# Experiment 3: Representation Invariance (Linear Probing)
# ---------------------------------------------------------------------------

def _run_exp3(cfg: dict):
    tag   = cfg["tag"]
    label = cfg["label"]
    get_loader   = cfg["get_loader"]
    model_fn     = cfg["make_model"]
    head_features = cfg["head_features"]
    num_classes  = cfg["num_classes"]

    print(f"\n{'='*60}")
    print(f"Experiment 3 [{label}]: Representation Invariance (Linear Probing)")
    print("="*60)

    torch.manual_seed(SEED)

    train1 = get_loader(0, train=True,  batch_size=BATCH_SIZE)
    train2 = get_loader(1, train=True,  batch_size=BATCH_SIZE)
    test2  = get_loader(1, train=False, batch_size=512)

    table_rows = []
    for mode in ("SGD", "DP-SGD"):
        print(f"\n--- Training backbone on Task 1 with {mode} ---")
        model = model_fn(seed=SEED).to(DEVICE)
        if mode == "SGD":
            model = train_sgd(model, train1, task_id=0, epochs=5, lr=LR,
                              device=DEVICE, desc=f"{mode}-T1")
        else:
            model = train_dpsgd(model, train1, task_id=0, epochs=5, lr=LR,
                                max_grad_norm=MAX_GRAD_NORM,
                                noise_multiplier=NOISE_MULTIPLIER,
                                delta=DELTA, device=DEVICE, desc=f"{mode}-T1")

        model.freeze_backbone()
        torch.manual_seed(SEED)
        model.heads[1] = nn.Linear(head_features, num_classes).to(DEVICE)

        print(f"  Linear probing Task 2 head (backbone frozen)…")
        model = train_sgd(model, train2, task_id=1, epochs=10, lr=LR,
                          device=DEVICE, desc=f"Probe-{mode}")

        acc = evaluate(model, test2, task_id=1, device=DEVICE)
        table_rows.append((mode, acc))
        print(f"  Task 2 accuracy (linear probe, {mode} backbone): {acc:.4f}")
        model.unfreeze_backbone()

    print("\n" + "-"*40)
    print(f"{'Backbone':<15} {'Task 2 Acc (linear probe)':>25}")
    print("-"*40)
    for mode, acc in table_rows:
        print(f"{mode:<15} {acc:>25.4f}")
    print("-"*40)

    _save_json(f"{tag}_exp3_linear_probe.json", {
        "experiment": "linear_probe",
        "dataset": label,
        "tag": tag,
        **{row[0]: float(row[1]) for row in table_rows},
    })


# ---------------------------------------------------------------------------
# Experiment 4: Forgetting Budget vs. Clipping / Noise
# ---------------------------------------------------------------------------

def _run_exp4(cfg: dict):
    tag   = cfg["tag"]
    label = cfg["label"]
    get_loader = cfg["get_loader"]
    model_fn   = cfg["make_model"]
    num_tasks  = cfg["num_tasks"]

    # Cap at 5 tasks to keep runtime reasonable for 10-task Permuted-MNIST
    num_tasks = min(num_tasks, 5)

    print(f"\n{'='*60}")
    print(f"Experiment 4 [{label}]: Forgetting Budget vs. C and σ")
    print("="*60)

    torch.manual_seed(SEED)

    C_VALUES     = [0.1, 0.5, 1.0, 2.0]
    SIGMA_VALUES = [0.0, 0.5, 1.0]
    EPOCHS_PER_TASK = 5

    train_loaders = [get_loader(t, train=True,  batch_size=BATCH_SIZE) for t in range(num_tasks)]
    test_loaders  = [get_loader(t, train=False, batch_size=512)        for t in range(num_tasks)]

    all_results = {sigma: {C: [] for C in C_VALUES} for sigma in SIGMA_VALUES}

    total_runs = len(SIGMA_VALUES) * len(C_VALUES)
    run_idx = 0
    for sigma in SIGMA_VALUES:
        for C in C_VALUES:
            run_idx += 1
            lbl = f"σ={sigma}, C={C}"
            print(f"\n[{run_idx}/{total_runs}] Sequential training — {lbl}")

            torch.manual_seed(SEED)
            model = model_fn(seed=SEED).to(DEVICE)

            if sigma == 0.0:
                model = train_clipped_sgd(
                    model, train_loaders[0], task_id=0,
                    epochs=EPOCHS_PER_TASK, lr=LR, max_norm=C,
                    device=DEVICE, desc=f"T1 {lbl}"
                )
            else:
                model = train_dpsgd(
                    model, train_loaders[0], task_id=0,
                    epochs=EPOCHS_PER_TASK, lr=LR,
                    max_grad_norm=C, noise_multiplier=sigma,
                    delta=DELTA, device=DEVICE, desc=f"T1 {lbl}"
                )

            acc_task1_after_t1 = evaluate(model, test_loaders[0], task_id=0, device=DEVICE)
            print(f"  Task 1 acc after training Task 1: {acc_task1_after_t1:.4f}")

            forgetting_curve = []
            for t in range(1, num_tasks):
                if sigma == 0.0:
                    model = train_clipped_sgd(
                        model, train_loaders[t], task_id=t,
                        epochs=EPOCHS_PER_TASK, lr=LR, max_norm=C,
                        device=DEVICE, desc=f"T{t+1} {lbl}"
                    )
                else:
                    model = train_dpsgd(
                        model, train_loaders[t], task_id=t,
                        epochs=EPOCHS_PER_TASK, lr=LR,
                        max_grad_norm=C, noise_multiplier=sigma,
                        delta=DELTA, device=DEVICE, desc=f"T{t+1} {lbl}"
                    )

                acc_task1_now = evaluate(model, test_loaders[0], task_id=0, device=DEVICE)
                forgetting = acc_task1_after_t1 - acc_task1_now
                forgetting_curve.append((t + 1, forgetting))
                print(f"  After Task {t+1}: Task 1 acc = {acc_task1_now:.4f}, forgetting = {forgetting:.4f}")

            all_results[sigma][C] = forgetting_curve

    fig, axes = plt.subplots(1, len(SIGMA_VALUES), figsize=(5 * len(SIGMA_VALUES), 5), sharey=True)
    cmap = plt.get_cmap("plasma")
    c_colors = {C: cmap(i / (len(C_VALUES) - 1)) for i, C in enumerate(C_VALUES)}

    for ax, sigma in zip(axes, SIGMA_VALUES):
        for C in C_VALUES:
            curve = all_results[sigma][C]
            if curve:
                task_indices, forgettings = zip(*curve)
                ax.plot(task_indices, forgettings, marker="o",
                        label=f"C={C}", color=c_colors[C], linewidth=2)
        ax.set_title(f"σ = {sigma}")
        ax.set_xlabel("Task index")
        ax.set_xticks(range(2, num_tasks + 1))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Cumulative forgetting (Task 1)")
    fig.suptitle(f"Exp 4 [{label}]: Forgetting Budget vs. Clipping Norm C and Noise σ", fontsize=12)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"{tag}_forgetting_budget.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")

    print(f"\nSummary [{label}] — final forgetting after Task {num_tasks}:")
    header = f"{'σ':<6} {'C':<6} {'Forgetting':>12}"
    print(header)
    print("-" * len(header))
    exp4_out = {
        "experiment": "forgetting_budget",
        "dataset": label,
        "tag": tag,
        "num_tasks": num_tasks,
        "runs": {},
    }
    for sigma in SIGMA_VALUES:
        for C in C_VALUES:
            curve = all_results[sigma][C]
            final = curve[-1][1] if curve else float("nan")
            print(f"{sigma:<6} {C:<6} {final:>12.4f}")
            exp4_out["runs"][f"sigma={sigma}_C={C}"] = {
                "curve": [(int(t), float(f)) for t, f in curve],
                "final_forgetting": float(final),
            }
    _save_json(f"{tag}_exp4_forgetting_budget.json", exp4_out)


# ---------------------------------------------------------------------------
# Top-level entry points (called by run_experiments.sh / run_all.py)
# ---------------------------------------------------------------------------

def exp1():
    _ensure_results()
    for cfg in _get_configs():
        _run_exp1(cfg)


def exp2():
    _ensure_results()
    for cfg in _get_configs():
        _run_exp2(cfg)


def exp3():
    _ensure_results()
    for cfg in _get_configs():
        _run_exp3(cfg)


def exp4():
    _ensure_results()
    for cfg in _get_configs():
        _run_exp4(cfg)
