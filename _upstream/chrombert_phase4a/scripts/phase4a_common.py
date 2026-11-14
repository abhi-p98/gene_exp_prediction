#!/usr/bin/env python3
"""Phase 4A shared models and helpers."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

from phase4a_paths import (
    CACHE_CB,
    CELLS,
    COHORT_DIR,
    D_MODEL,
    E3A_HUMAN,
    P3A_SCRIPTS,
    P3B_SCRIPTS,
    TRAIN_CFG,
)

sys.path.insert(0, str(P3A_SCRIPTS))
from phase3a_common import cell_centered_delta, gene_cell_pivot, pairwise_diff_metrics  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        pear = spear = float("nan")
    else:
        pear = float(pearsonr(y_true, y_pred).statistic)
        spear = float(spearmanr(y_true, y_pred).statistic)
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": pear,
        "spearman": spear,
        "n": int(len(y_true)),
    }


def summarize(vals: list[float]) -> dict[str, float]:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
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


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=default))


def load_cohort_with_mix() -> dict[str, Any]:
    """Load E3A-CB-COMMON + align E_I / E_S / E_IS via e3a_row_index."""
    rows = pd.read_parquet(COHORT_DIR / "e3a_cb_common_rows.parquet")
    splits_npz = np.load(COHORT_DIR / "e3a_cb_common_split_indices.npz")
    feats = np.load(COHORT_DIR / "e3a_cb_common_features.npz", allow_pickle=True)
    e3a_idx = np.asarray(feats["e3a_row_index"], dtype=np.int64)
    e3 = np.load(E3A_HUMAN / "embeddings_primary.npz", allow_pickle=True)
    # verify join integrity on sample_id
    e3_sid = np.asarray(e3["sample_id"]).astype(str)
    cohort_sid = np.asarray(feats["sample_id"]).astype(str)
    assert np.array_equal(e3_sid[e3a_idx], cohort_sid), "E3A sample_id join mismatch"
    splits = {k: np.asarray(splits_npz[k], dtype=np.int64) for k in ("train", "validation", "test")}
    return {
        "rows": rows,
        "splits": splits,
        "y": np.asarray(feats["target"], dtype=np.float64),
        "E_I": np.asarray(e3["E_I"], dtype=np.float32)[e3a_idx],
        "E_S": np.asarray(e3["E_S"], dtype=np.float32)[e3a_idx],
        "E_IS": np.asarray(e3["E_IS"], dtype=np.float32)[e3a_idx],
        "cb_gene_index": np.asarray(feats["cb_gene_index"], dtype=np.int64),
        "gene_id": np.asarray(feats["gene_id"]).astype(str),
        "cell_type": np.asarray(feats["cell_type"]).astype(str),
        "e3a_row_index": e3a_idx,
    }


def load_region_emb(cb_gene_index: np.ndarray) -> np.ndarray:
    with h5py.File(CACHE_CB / "chrombert_region_emb.hdf5", "r") as f:
        all_emb = np.asarray(f["region_emb"][:], dtype=np.float32)
    return all_emb[cb_gene_index]


def evaluate_full(pred: np.ndarray, data: dict, split: str = "test") -> dict[str, Any]:
    y = data["y"]
    idx = data["splits"][split]
    cell = data["cell_type"]
    rows = data["rows"]
    abs_m = compute_metrics(y[idx], pred[idx])
    pc = {}
    for c in CELLS:
        m = cell[idx] == c
        pc[c] = compute_metrics(y[idx][m], pred[idx][m])
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    tw = gene_cell_pivot(rows, y, mask).dropna()
    pw = gene_cell_pivot(rows, pred, mask).reindex(tw.index).dropna()
    common = tw.index.intersection(pw.index)
    tw, pw = tw.loc[common], pw.loc[common]
    d_true = cell_centered_delta(tw).to_numpy().ravel()
    d_pred = cell_centered_delta(pw).to_numpy().ravel()
    return {
        "absolute": abs_m,
        "per_cell": pc,
        "delta": compute_metrics(d_true, d_pred),
        "pairwise": pairwise_diff_metrics(tw, pw),
        "n_complete_genes": int(len(common)),
    }


def _mlp_head(in_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )


class ConcatMLP(nn.Module):
    def __init__(self, in_dim: int, dropout: float = 0.1, widths: tuple[int, ...] | None = None) -> None:
        super().__init__()
        if widths is None:
            self.net = _mlp_head(in_dim, dropout)
        else:
            layers: list[nn.Module] = []
            d = in_dim
            for i, w in enumerate(widths):
                layers += [nn.Linear(d, w), nn.ReLU()]
                if i >= len(widths) - 2:
                    layers.append(nn.Dropout(dropout))
                d = w
            layers.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CondFiLM(nn.Module):
    def __init__(self, mix_dim: int = 1024, d: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d), nn.ReLU())
        self.adapter_mix = nn.Sequential(nn.Linear(mix_dim, d), nn.LayerNorm(d), nn.ReLU())
        self.film = nn.Sequential(nn.Linear(d, d * 2), nn.ReLU(), nn.Linear(d * 2, d * 2))
        self.head = _mlp_head(d * 2, dropout)

    def forward(self, cb: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        z_cb = self.adapter_cb(cb)
        z_mix = self.adapter_mix(mix)
        gamma, beta = self.film(z_mix).chunk(2, dim=-1)
        z_state = (1.0 + gamma) * z_cb + beta
        return self.head(torch.cat([z_state, z_mix], dim=-1)).squeeze(-1)


class CondGated(nn.Module):
    def __init__(self, mix_dim: int = 1024, d: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d), nn.ReLU())
        self.adapter_mix = nn.Sequential(nn.Linear(mix_dim, d), nn.LayerNorm(d), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.delta = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.head = _mlp_head(d * 2, dropout)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.constant_(self.gate[-1].bias, float(TRAIN_CFG["gate_bias_init"]))

    def forward(self, cb: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        z_cb = self.adapter_cb(cb)
        z_mix = self.adapter_mix(mix)
        g = torch.sigmoid(self.gate(z_mix))
        z_state = z_cb + g * self.delta(z_mix)
        return self.head(torch.cat([z_state, z_mix], dim=-1)).squeeze(-1)


class CondBilinear(nn.Module):
    """Low-rank multiplicative interaction: u⊙v with U(z_cb), V(z_mix)."""

    def __init__(self, mix_dim: int = 1024, d: int = D_MODEL, rank: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d), nn.ReLU())
        self.adapter_mix = nn.Sequential(nn.Linear(mix_dim, d), nn.LayerNorm(d), nn.ReLU())
        self.U = nn.Linear(d, rank)
        self.V = nn.Linear(d, rank)
        self.head = _mlp_head(d * 2 + rank, dropout)

    def forward(self, cb: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        z_cb = self.adapter_cb(cb)
        z_mix = self.adapter_mix(mix)
        inter = self.U(z_cb) * self.V(z_mix)
        return self.head(torch.cat([z_cb, z_mix, inter], dim=-1)).squeeze(-1)


class PairDS(Dataset):
    def __init__(self, idx, C, M, y):
        self.idx = np.asarray(idx, dtype=np.int64)
        self.C, self.M = C, M
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(self.C[j]), torch.from_numpy(self.M[j]), torch.tensor(self.y[j])


class FlatDS(Dataset):
    def __init__(self, idx, X, y):
        self.idx = np.asarray(idx, dtype=np.int64)
        self.X, self.y = X, y.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(self.X[j]), torch.tensor(self.y[j])


@torch.no_grad()
def predict_pair(model, C, M, device, batch=512):
    model.eval()
    outs = []
    for s in range(0, len(C), batch):
        cb = torch.from_numpy(C[s : s + batch]).to(device)
        mix = torch.from_numpy(M[s : s + batch]).to(device)
        outs.append(model(cb, mix).detach().cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def predict_flat(model, X, device, batch=512):
    model.eval()
    outs = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s : s + batch]).to(device)
        outs.append(model(xb).detach().cpu().numpy())
    return np.concatenate(outs)


def train_pair(model, C, M, y, tr, va, device, seed):
    cfg = TRAIN_CFG
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        PairDS(tr, C, M, y),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        pin_memory=True,
    )
    best_val, best_state, best_epoch, patience = float("inf"), None, -1, int(cfg["patience"])
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        for cb, mix, yb in loader:
            cb = cb.to(device, non_blocking=True)
            mix = mix.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(cb, mix) - yb) ** 2)
            loss.backward()
            opt.step()
        pred_va = predict_pair(model, C[va], M[va], device)
        val_mse = float(mean_squared_error(y[va], pred_va))
        if val_mse < best_val - 1e-12:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        if patience <= 0:
            break
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_val


def train_flat(model, X, y, tr, va, device, seed):
    cfg = TRAIN_CFG
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        FlatDS(tr, X, y),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        pin_memory=True,
    )
    best_val, best_state, best_epoch, patience = float("inf"), None, -1, int(cfg["patience"])
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(xb) - yb) ** 2)
            loss.backward()
            opt.step()
        pred_va = predict_flat(model, X[va], device)
        val_mse = float(mean_squared_error(y[va], pred_va))
        if val_mse < best_val - 1e-12:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        if patience <= 0:
            break
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_val


def choose_widths(target_params: int, in_dim: int) -> tuple[int, ...]:
    candidates = [
        (256, 128),
        (512, 128),
        (512, 256, 128),
        (640, 256, 128),
        (768, 256, 128),
        (512, 512, 256, 128),
        (768, 512, 256, 128),
        (1024, 512, 256, 128),
    ]
    best, best_diff = candidates[0], 1e18
    for w in candidates:
        n = count_params(ConcatMLP(in_dim, widths=w))["trainable"]
        d = abs(n - target_params)
        if d < best_diff:
            best, best_diff = w, d
    return best
