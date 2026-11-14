"""Shared helpers for Phase-1 HiCF TSS-row diagnostic heads."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from paths import COHORT_DIR, EXISTING_CENTRAL_ROW, SEEDS, TRAIN_CFG, CENTER_IDX


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise RuntimeError("non-finite targets/predictions")
    pear = pearsonr(y_true, y_pred)
    spear = spearmanr(y_true, y_pred)
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pear.statistic),
        "spearman": float(spear.statistic),
        "n": int(len(y_true)),
    }


def summarize(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "n": int(len(a)),
    }


def count_params(model: nn.Module) -> dict[str, int]:
    return {
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total": int(sum(p.numel() for p in model.parameters())),
    }


def load_cohort() -> dict[str, Any]:
    rows = pd.read_parquet(COHORT_DIR / "e3a_cb_common_rows.parquet")
    genes = pd.read_parquet(COHORT_DIR / "e3a_cb_common_genes.parquet")
    splits_npz = np.load(COHORT_DIR / "e3a_cb_common_split_indices.npz")
    feats = np.load(COHORT_DIR / "e3a_cb_common_features.npz", allow_pickle=True)
    splits = {k: np.asarray(splits_npz[k], dtype=np.int64) for k in ("train", "validation", "test")}
    y = np.asarray(feats["target"], dtype=np.float64)
    # Prefer cohort feature target; assert matches log2_TPM_plus_1
    y_row = rows["log2_TPM_plus_1"].to_numpy(dtype=np.float64)
    if not np.allclose(y, y_row, equal_nan=False):
        raise RuntimeError("target mismatch vs rows.log2_TPM_plus_1")
    return {
        "rows": rows,
        "genes": genes,
        "splits": splits,
        "y": y,
        "Xh": np.asarray(feats["central_patch"], dtype=np.float32),
        "e3a_row_index": np.asarray(feats["e3a_row_index"], dtype=np.int64),
    }


def load_central_row(n_expected: int | None = None) -> np.ndarray:
    """Read-only load of audited cohort-aligned central_row [N,15,1024]."""
    if not EXISTING_CENTRAL_ROW.is_file():
        raise FileNotFoundError(EXISTING_CENTRAL_ROW)
    z = np.load(EXISTING_CENTRAL_ROW)
    arr = np.asarray(z["central_row"])
    if n_expected is not None and arr.shape[0] != n_expected:
        raise RuntimeError(f"central_row N={arr.shape[0]} != expected {n_expected}")
    return arr


class HiCFPatchMLP(nn.Module):
    """Validated Phase-2 HiCF central-patch head (1024 -> 256 -> 128 -> 1)."""

    def __init__(self, in_dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CenterOffCenterMLP(nn.Module):
    """Optional H3: equal adapters on center + off-center mean, concat head."""

    def __init__(self, in_dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_c = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU())
        self.adapter_o = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2048] = concat(center, offcenter_mean)
        c, o = x[:, :1024], x[:, 1024:]
        z = torch.cat([self.adapter_c(c), self.adapter_o(o)], dim=-1)
        return self.head(z).squeeze(-1)


@torch.no_grad()
def predict_vec(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, X.shape[0], batch_size):
        xb = torch.as_tensor(X[s : s + batch_size], dtype=torch.float32, device=device)
        outs.append(model(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def train_mlp_on_vectors(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    splits: dict[str, np.ndarray],
    seed: int,
    device: torch.device,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or TRAIN_CFG
    set_seed(seed)
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    scaler = StandardScaler()
    scaler.fit(X[tr])
    Xtr = scaler.transform(X[tr]).astype(np.float32)
    Xva = scaler.transform(X[va]).astype(np.float32)
    Xte = scaler.transform(X[te]).astype(np.float32)
    ytr = y[tr].astype(np.float32)
    yva = y[va].astype(np.float64)
    yte = y[te].astype(np.float64)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    loss_fn = nn.MSELoss()
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    patience = int(cfg["patience"])
    history = []
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            running += float(loss.item()) * xb.shape[0]
            n_seen += xb.shape[0]
        train_mse = running / max(n_seen, 1)
        pred_va = predict_vec(model, Xva, device, int(cfg["batch_size"]))
        val_mse = float(mean_squared_error(yva, pred_va))
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": val_mse})
        if val_mse < best_val - 1e-12:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        if epoch == 1 or epoch % 20 == 0 or patience == 0:
            print(
                f"[seed={seed}] ep={epoch:03d} train={train_mse:.4f} val={val_mse:.4f} "
                f"best={best_epoch}/{best_val:.4f} pat={patience}",
                flush=True,
            )
        if patience <= 0:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    pred_tr = predict_vec(model, Xtr, device, int(cfg["batch_size"]))
    pred_va = predict_vec(model, Xva, device, int(cfg["batch_size"]))
    pred_te = predict_vec(model, Xte, device, int(cfg["batch_size"]))
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "history": history,
        "param_counts": count_params(model),
        "scaler_mean": scaler.mean_.astype(np.float64),
        "scaler_scale": scaler.scale_.astype(np.float64),
        "metrics": {
            "train": compute_metrics(y[tr], pred_tr),
            "validation": compute_metrics(yva, pred_va),
            "test": compute_metrics(yte, pred_te),
        },
        "pred_validation": pred_va,
        "pred_test": pred_te,
        "state_dict": best_state,
    }
