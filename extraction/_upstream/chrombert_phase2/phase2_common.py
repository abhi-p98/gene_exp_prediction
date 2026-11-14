#!/usr/bin/env python3
"""Shared helpers for Phase-2 expression probes."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from phase2_paths import CACHE_DIR, COHORT_DIR, SEEDS, TRAIN_CFG


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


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
    return {
        "rows": rows,
        "genes": genes,
        "splits": splits,
        "y": np.asarray(feats["target"], dtype=np.float64),
        "Xh": np.asarray(feats["central_patch"], dtype=np.float32),
        "Xe": np.asarray(feats["E_S"], dtype=np.float32),
        "cb_gene_index": np.asarray(feats["cb_gene_index"], dtype=np.int64),
    }


def load_region_emb_for_rows(cb_gene_index: np.ndarray) -> np.ndarray:
    path = CACHE_DIR / "chrombert_region_emb.hdf5"
    with h5py.File(path, "r") as f:
        all_emb = np.asarray(f["region_emb"][:], dtype=np.float32)
    return all_emb[cb_gene_index]


def open_regulator_store():
    return h5py.File(CACHE_DIR / "chrombert_regulator_emb.hdf5", "r")


class MLP768(nn.Module):
    """Standard small MLP on 768-d region emb (CB-768 / HiCF-style)."""

    def __init__(self, in_dim: int = 768, dropout: float = 0.1) -> None:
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


class MLP768Large(nn.Module):
    """Capacity-control MLP; width chosen to approx-match CB-RegQ params."""

    def __init__(self, in_dim: int = 768, dropout: float = 0.1, widths: tuple[int, ...] = (512, 512, 256, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for i, w in enumerate(widths):
            layers.append(nn.Linear(d, w))
            layers.append(nn.ReLU())
            if i >= len(widths) - 2:
                layers.append(nn.Dropout(dropout))
            d = w
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HiCFPatchMLP(nn.Module):
    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class E9StyleFusion(nn.Module):
    """E5B/E9 A_e5b_concat: dual adapters + concat head."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_hicf = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        self.adapter_es = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x_h: torch.Tensor, x_e: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.adapter_hicf(x_h), self.adapter_es(x_e)], dim=-1)
        return self.head(z).squeeze(-1)


class CBRegQ(nn.Module):
    """Regulator-aware ChromBERT probe with Q learned queries + cross-attention."""

    def __init__(
        self,
        n_regulators: int = 1073,
        in_dim: int = 768,
        d_model: int = 256,
        n_queries: int = 8,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_regulators = n_regulators
        self.d_model = d_model
        self.n_queries = n_queries
        self.proj = nn.Linear(in_dim, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, R, 768]
        h = self.ln(self.proj(x))  # [B, R, d]
        B = h.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, d]
        attn_out, _ = self.cross_attn(query=q, key=h, value=h, need_weights=False)
        # learned attention pooling over Q
        w = torch.softmax(self.pool_score(attn_out).squeeze(-1), dim=-1)  # [B, Q]
        pooled = torch.sum(attn_out * w.unsqueeze(-1), dim=1)  # [B, d]
        return self.head(pooled).squeeze(-1)


@torch.no_grad()
def predict_vec(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, X.shape[0], batch_size):
        xb = torch.as_tensor(X[s : s + batch_size], dtype=torch.float32, device=device)
        outs.append(model(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def predict_fusion(
    model: nn.Module,
    Xh: np.ndarray,
    Xe: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, Xh.shape[0], batch_size):
        hb = torch.as_tensor(Xh[s : s + batch_size], dtype=torch.float32, device=device)
        eb = torch.as_tensor(Xe[s : s + batch_size], dtype=torch.float32, device=device)
        outs.append(model(hb, eb).detach().cpu().numpy().astype(np.float64))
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
    from torch.utils.data import DataLoader, TensorDataset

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
        "pred_train": pred_tr,
        "pred_validation": pred_va,
        "pred_test": pred_te,
        "state_dict": best_state,
    }


def per_cell_metrics(rows: pd.DataFrame, split_idx: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, dict]:
    sub = rows.iloc[split_idx].reset_index(drop=True)
    y_s = y[split_idx]
    out = {}
    for cell in ("GM12878", "K562", "IMR90"):
        m = (sub["cell_type"].astype(str) == cell).to_numpy()
        out[cell] = compute_metrics(y_s[m], pred[m])
    return out
