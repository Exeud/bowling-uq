"""Small torch multilayer perceptrons and deterministic minibatch training."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable

import torch
from torch import nn

NET_DEFAULTS: dict[str, object] = {
    "hidden": 64,
    "layers": 2,
    "lr": 1e-3,
    "batch_size": 256,
    "max_epochs": 400,
    "patience": 30,
    "weight_decay": 0.0,
}


def mlp(d_in: int, d_out: int, hidden: int = 64, layers: int = 2) -> nn.Sequential:
    """A feed-forward net: ``layers`` Linear+SiLU hidden blocks followed by Linear."""
    modules: list[nn.Module] = []
    width = d_in
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.SiLU()]
        width = hidden
    modules.append(nn.Linear(width, d_out))
    return nn.Sequential(*modules)


def train_net(
    net: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    X: torch.Tensor,
    Y: torch.Tensor,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    seed: int,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    weight_decay: float,
) -> dict:
    """Adam training with deterministic shuffles, validation early stopping and best-state restore."""
    start = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best_state = copy.deepcopy(net.state_dict())
    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, float | int]] = []
    n = len(X)

    def validation_loss() -> float:
        with torch.no_grad():
            return float(loss_fn(net(X_val), Y_val).item())

    for epoch in range(max_epochs):
        order = torch.randperm(n, generator=gen)
        total = 0.0
        for first in range(0, n, batch_size):
            idx = order[first : first + batch_size]
            opt.zero_grad()
            loss = loss_fn(net(X[idx]), Y[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        val_loss = validation_loss()
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
        if val_loss < best_val - 1e-12:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    net.load_state_dict(best_state)
    return {
        "train_s": time.perf_counter() - start,
        "epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "n_params": sum(p.numel() for p in net.parameters()),
        "history": history,
    }
