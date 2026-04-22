"""Training loops: standard SGD, clipped SGD, DP-SGD (opacus)."""
from __future__ import annotations

import copy
from typing import Callable, Optional

import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Shared evaluation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader, task_id: int, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, task_id)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    model.train()
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Standard SGD training
# ---------------------------------------------------------------------------

def train_sgd(
    model: nn.Module,
    train_loader,
    task_id: int,
    epochs: int,
    lr: float,
    device: torch.device,
    step_callback: Optional[Callable[[int, nn.Module], None]] = None,
    desc: str = "SGD",
) -> nn.Module:
    model = model.to(device)
    model.train()
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.CrossEntropyLoss()
    step = 0
    for epoch in range(epochs):
        for x, y in tqdm(train_loader, desc=f"{desc} epoch {epoch+1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, task_id), y)
            loss.backward()
            optimizer.step()
            step += 1
            if step_callback is not None:
                step_callback(step, model)
    return model


# ---------------------------------------------------------------------------
# Clipped SGD (no noise)
# ---------------------------------------------------------------------------

def train_clipped_sgd(
    model: nn.Module,
    train_loader,
    task_id: int,
    epochs: int,
    lr: float,
    max_norm: float,
    device: torch.device,
    step_callback: Optional[Callable[[int, nn.Module], None]] = None,
    desc: str = "ClipSGD",
) -> nn.Module:
    model = model.to(device)
    model.train()
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.CrossEntropyLoss()
    step = 0
    for epoch in range(epochs):
        for x, y in tqdm(train_loader, desc=f"{desc} epoch {epoch+1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, task_id), y)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm
            )
            optimizer.step()
            step += 1
            if step_callback is not None:
                step_callback(step, model)
    return model


# ---------------------------------------------------------------------------
# DP-SGD via opacus
# ---------------------------------------------------------------------------

def train_dpsgd(
    model: nn.Module,
    train_loader,
    task_id: int,
    epochs: int,
    lr: float,
    max_grad_norm: float,
    noise_multiplier: float,
    delta: float,
    device: torch.device,
    step_callback: Optional[Callable[[int, nn.Module], None]] = None,
    desc: str = "DP-SGD",
    max_physical_batch_size: int = 64,
) -> nn.Module:
    """Train with DP-SGD using opacus. Returns the unwrapped model."""
    model = model.to(device)
    model.train()

    # Opacus requires that only the backbone + active task head receive per-sample
    # gradients. Other heads must NOT be in the optimizer param group, otherwise
    # opacus cannot find grad_samples for params that never got a gradient.
    active_params = (
        list(model.backbone.parameters())
        + list(model.heads[task_id].parameters())
    )
    # Temporarily disable grad for all other heads so hooks don't fire on them
    inactive_head_params = []
    for i, head in enumerate(model.heads):
        if i != task_id:
            for p in head.parameters():
                if p.requires_grad:
                    p.requires_grad_(False)
                    inactive_head_params.append(p)

    optimizer = torch.optim.SGD(active_params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    privacy_engine = PrivacyEngine()
    model, optimizer, private_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        poisson_sampling=False,  # accountant-free; simpler for experiments
    )

    step = 0
    for epoch in range(epochs):
        with BatchMemoryManager(
            data_loader=private_loader,
            max_physical_batch_size=max_physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_loader:
            for x, y in tqdm(memory_safe_loader, desc=f"{desc} epoch {epoch+1}/{epochs}", leave=False):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x, task_id), y)
                loss.backward()
                # optimizer.step() accumulates micro-batches; a logical step fires
                # when the optimizer is NOT in the middle of accumulation.
                optimizer.step()
                if not optimizer._is_last_step_skipped:
                    step += 1
                    if step_callback is not None:
                        unwrapped = model._module if hasattr(model, "_module") else model
                        step_callback(step, unwrapped)

    # Unwrap the opacus model and detach from all opacus hooks.
    wrapped_module = model._module if hasattr(model, "_module") else model
    # Restore grad for all inactive heads on the wrapped module
    for p in inactive_head_params:
        p.requires_grad_(True)

    # Build a clean copy: same architecture, weights copied, no opacus hooks.
    # Use deepcopy of the wrapped module (already holds correct weights) then
    # detach from opacus by round-tripping through state_dict into a fresh instance.
    clean = copy.deepcopy(wrapped_module)
    return clean


# ---------------------------------------------------------------------------
# Utility: train a model to convergence on a single task
# ---------------------------------------------------------------------------

def train_task_to_convergence(
    model: nn.Module,
    train_loader,
    task_id: int,
    epochs: int,
    lr: float,
    mode: str,  # "sgd" | "clip" | "dpsgd"
    device: torch.device,
    max_grad_norm: float = 1.0,
    noise_multiplier: float = 1.0,
    delta: float = 1e-5,
) -> nn.Module:
    if mode == "sgd":
        return train_sgd(model, train_loader, task_id, epochs, lr, device)
    elif mode == "clip":
        return train_clipped_sgd(model, train_loader, task_id, epochs, lr, max_grad_norm, device)
    elif mode == "dpsgd":
        return train_dpsgd(
            model, train_loader, task_id, epochs, lr,
            max_grad_norm, noise_multiplier, delta, device
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
