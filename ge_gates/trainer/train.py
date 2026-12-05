"""Training loop with epoch history (verified phase4a + hpo3 train_unit)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from ge_gates.models.components import set_seed
from ge_gates.models.registry import DIMS, SPECS

from .datasets import FlatDS, PairDS


@torch.no_grad()
def predict_pair(model, C, M, device, batch: int = 512):
    model.eval()
    outs = []
    for s in range(0, len(C), batch):
        cb = torch.from_numpy(C[s : s + batch]).to(device)
        mix = torch.from_numpy(M[s : s + batch]).to(device)
        outs.append(model(cb, mix).detach().cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def predict_flat(model, X, device, batch: int = 512):
    model.eval()
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s : s + batch]).to(device)
        outs.append(model(xb).detach().cpu().numpy())
    return np.concatenate(outs)


def train_with_history(model, arrays, name, fd, device, seed, cfg):
    """Mirror phase4a train_flat/train_pair with epoch-level history recording.

    Optional ``cfg['max_steps']`` caps optimizer steps per epoch (integration smoke only).
    """
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    g = torch.Generator()
    g.manual_seed(seed)
    max_steps = cfg.get("max_steps")
    max_steps = int(max_steps) if max_steps is not None else None

    if name.startswith("GES_"):
        _, target, source, _ = SPECS[name]
        C, M = arrays[target], arrays[source]
        loader = DataLoader(
            PairDS(fd.tr, C, M, fd.y),
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            generator=g,
            pin_memory=torch.device(device).type == "cuda",
        )

        def step_batch(batch):
            cb, mix, yb = batch
            cb = cb.to(device, non_blocking=True)
            mix = mix.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            return torch.mean((model(cb, mix) - yb) ** 2)

        def val_mse():
            pred = predict_pair(model, C[fd.va], M[fd.va], device)
            return float(mean_squared_error(fd.y[fd.va], pred))
    else:
        X = np.concatenate([arrays[k] for k in DIMS], axis=1)
        loader = DataLoader(
            FlatDS(fd.tr, X, fd.y),
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            generator=g,
            pin_memory=torch.device(device).type == "cuda",
        )

        def step_batch(batch):
            xb, yb = batch
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            return torch.mean((model(xb) - yb) ** 2)

        def val_mse():
            pred = predict_flat(model, X[fd.va], device)
            return float(mean_squared_error(fd.y[fd.va], pred))

    best_val, best_state, best_epoch = float("inf"), None, -1
    patience = int(cfg["patience"])
    history = []
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        losses = []
        steps = 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = step_batch(batch)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        vmse = val_mse()
        improved = vmse < best_val - 1e-12
        if improved:
            best_val, best_epoch = vmse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(losses)) if losses else float("nan"),
                "val_mse": vmse,
                "best_val_mse": best_val,
                "patience_left": patience,
                "improved": improved,
                "n_steps": steps,
            }
        )
        if patience <= 0:
            break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = max(1, int(cfg["max_epochs"]))
        best_val = float(history[-1]["val_mse"]) if history else float("inf")
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_val, history
