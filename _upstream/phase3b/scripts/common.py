"""Shared data loading, model definitions and training for Phase-3B."""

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
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from paths import CACHE_CB, CELLS, CENTER_IDX, COHORT_DIR, D_MODEL, GENES_PER_BATCH, PHASE1_REPS, TRAIN_CFG


# ----------------------------------------------------------------------------- utils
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

    def _default(o: Any):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def count_params(model: nn.Module) -> dict[str, int]:
    return {
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total": int(sum(p.numel() for p in model.parameters())),
    }


def module_param_counts(model: nn.Module) -> dict[str, int]:
    out = {name: int(sum(p.numel() for p in mod.parameters() if p.requires_grad)) for name, mod in model.named_children()}
    out["_all"] = count_params(model)["trainable"]
    return out


# ----------------------------------------------------------------------------- data
def load_cohort_and_inputs() -> dict[str, Any]:
    rows = pd.read_parquet(COHORT_DIR / "e3a_cb_common_rows.parquet")
    splits_npz = np.load(COHORT_DIR / "e3a_cb_common_split_indices.npz")
    feats = np.load(COHORT_DIR / "e3a_cb_common_features.npz", allow_pickle=True)
    splits = {k: np.asarray(splits_npz[k], dtype=np.int64) for k in ("train", "validation", "test")}
    y = np.asarray(feats["target"], dtype=np.float64)
    cb_gene_index = np.asarray(feats["cb_gene_index"], dtype=np.int64)
    with h5py.File(CACHE_CB / "chrombert_region_emb.hdf5", "r") as f:
        Xcb = np.asarray(f["region_emb"][:], dtype=np.float32)[cb_gene_index]
    z = np.load(PHASE1_REPS, allow_pickle=True)
    H_row = np.asarray(z["H_row"], dtype=np.float32)
    H0 = np.asarray(z["H0_center"], dtype=np.float32)
    p1_gene = np.asarray(z["gene_id"]).astype(str)
    p1_cell = np.asarray(z["cell_type"]).astype(str)
    p1_row = np.asarray(z["cohort_row_index"], dtype=np.int64)
    Xh = np.asarray(feats["central_patch"], dtype=np.float32)
    gene_id = np.asarray(feats["gene_id"]).astype(str)
    cell_type = np.asarray(feats["cell_type"]).astype(str)
    align = {
        "H0_equals_cohort_central_patch": bool(np.allclose(H0, Xh)),
        "H_row_center_equals_H0": bool(np.allclose(H_row[:, CENTER_IDX, :], H0)),
        "phase1_cohort_row_index_is_identity": bool((p1_row == np.arange(len(y))).all()),
        "phase1_gene_id_matches": bool((p1_gene == gene_id).all()),
        "phase1_cell_type_matches": bool((p1_cell == cell_type).all()),
        "phase1_y_matches": bool(np.allclose(np.asarray(z["y"], dtype=np.float64), y)),
    }
    if not all(align.values()):
        raise RuntimeError(f"HiCF / cohort alignment failed: {align}")
    return {
        "rows": rows,
        "splits": splits,
        "y": y,
        "Xcb": Xcb,
        "H_row": H_row,
        "H0": H0,
        "cb_gene_index": cb_gene_index,
        "gene_id": gene_id,
        "cell_type": cell_type,
        "chromosome": np.asarray(feats["chromosome"]).astype(str),
        "alignment_checks": align,
    }


def scale_modalities(Xcb: np.ndarray, H_row: np.ndarray, tr: np.ndarray):
    """Train-only scalers exactly as Phase 2A/2B; returns scaled CB and scaled HiCF center token."""
    sc_cb = StandardScaler().fit(Xcb[tr])
    C = sc_cb.transform(Xcb).astype(np.float32)
    sc_h = StandardScaler().fit(H_row[tr].reshape(-1, H_row.shape[-1]))
    Hc = sc_h.transform(H_row[:, CENTER_IDX, :]).astype(np.float32)
    meta = {
        "cb_mean": sc_cb.mean_.astype(np.float64),
        "cb_scale": sc_cb.scale_.astype(np.float64),
        "hicf_mean": sc_h.mean_.astype(np.float64),
        "hicf_scale": sc_h.scale_.astype(np.float64),
    }
    return C, Hc, meta


def build_triplets(gene_id: np.ndarray, cell_type: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(genes[G] sorted, trip[G,3]) with trip[g,k] = row of gene g in CELLS[k]."""
    idx: dict[str, dict[str, int]] = {}
    for i, (g, c) in enumerate(zip(gene_id, cell_type)):
        idx.setdefault(g, {})[c] = i
    genes = np.asarray(sorted(g for g, m in idx.items() if set(m) == set(CELLS)), dtype=object)
    trip = np.asarray([[idx[g][c] for c in CELLS] for g in genes], dtype=np.int64)
    return genes, trip


# ----------------------------------------------------------------------------- modules
def make_adapter(in_dim: int, d: int = D_MODEL, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))


def make_fusion_head(in_dim: int, dropout: float = 0.1, hidden: int = 256) -> nn.Sequential:
    """Validated C1/D0 head: in→hidden→ReLU→Drop→128→ReLU→Drop→1 (hidden=256 for F0)."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )


def make_small_head(in_dim: int, dropout: float = 0.1, zero_last: bool = False) -> nn.Sequential:
    """in→128→ReLU→Drop→1 (Phase-2A C0 head family)."""
    head = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    if zero_last:
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    return head


def zero_linear(in_dim: int, out_dim: int) -> nn.Linear:
    lin = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class F0_Concat(nn.Module):
    """Phase-2A C1 / Phase-2B D0: concat(c, h) → validated head. hidden>256 gives F0-CAP."""

    needs_triplets = False

    def __init__(self, dropout: float = 0.1, hidden: int = 256) -> None:
        super().__init__()
        self.adapter_cb = make_adapter(768, D_MODEL, dropout)
        self.adapter_h = make_adapter(1024, D_MODEL, dropout)
        self.head = make_fusion_head(2 * D_MODEL, dropout, hidden)

    def forward(self, cb, hc, return_parts: bool = False):
        pred = self.head(torch.cat([self.adapter_cb(cb), self.adapter_h(hc)], dim=-1)).squeeze(-1)
        return (pred, {}) if return_parts else pred


class F1_BaselineState(nn.Module):
    """y = mu(c) + Delta(c, h); centered=True gives F1C (Delta centered within each gene triplet)."""

    def __init__(self, dropout: float = 0.1, centered: bool = False) -> None:
        super().__init__()
        self.centered = centered
        self.needs_triplets = centered
        self.adapter_cb = make_adapter(768, D_MODEL, dropout)
        self.adapter_h = make_adapter(1024, D_MODEL, dropout)
        self.mu_head = make_small_head(D_MODEL, dropout)
        self.state_head = make_small_head(2 * D_MODEL, dropout, zero_last=True)

    def forward(self, cb, hc, return_parts: bool = False):
        c = self.adapter_cb(cb)
        h = self.adapter_h(hc)
        mu = self.mu_head(c).squeeze(-1)
        delta = self.state_head(torch.cat([c, h], dim=-1)).squeeze(-1)
        if self.centered:
            if delta.shape[0] % 3:
                raise RuntimeError("F1C requires complete gene triplets in each batch")
            d3 = delta.view(-1, 3)
            used = (d3 - d3.mean(dim=1, keepdim=True)).reshape(-1)
        else:
            used = delta
        pred = mu + used
        if return_parts:
            return pred, {"mu": mu, "delta_raw": delta, "delta_used": used}
        return pred


class F2_FiLM(nn.Module):
    """HiCF → FiLM(gamma, beta) on ChromBERT: c' = (1+gamma)⊙c + beta; zero-init so c' = c at start."""

    needs_triplets = False

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = make_adapter(768, D_MODEL, dropout)
        self.adapter_h = make_adapter(1024, D_MODEL, dropout)
        self.film = zero_linear(D_MODEL, 2 * D_MODEL)
        self.head = make_fusion_head(D_MODEL, dropout)

    def forward(self, cb, hc, return_parts: bool = False):
        c = self.adapter_cb(cb)
        h = self.adapter_h(hc)
        gamma, beta = self.film(h).chunk(2, dim=-1)
        cp = (1.0 + gamma) * c + beta
        pred = self.head(cp).squeeze(-1)
        if return_parts:
            return pred, {"gamma": gamma, "beta": beta, "c": c}
        return pred


class F3_GatedResidual(nn.Module):
    """c' = c + sigmoid(W_g[c;h]) ⊙ phi(h); phi zero-init so c' = c at start (feature-wise gate)."""

    needs_triplets = False

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = make_adapter(768, D_MODEL, dropout)
        self.adapter_h = make_adapter(1024, D_MODEL, dropout)
        self.phi = zero_linear(D_MODEL, D_MODEL)
        self.gate = nn.Linear(2 * D_MODEL, D_MODEL)
        self.head = make_fusion_head(D_MODEL, dropout)

    def forward(self, cb, hc, return_parts: bool = False):
        c = self.adapter_cb(cb)
        h = self.adapter_h(hc)
        r = self.phi(h)
        g = torch.sigmoid(self.gate(torch.cat([c, h], dim=-1)))
        cp = c + g * r
        pred = self.head(cp).squeeze(-1)
        if return_parts:
            return pred, {"gate": g, "r": r, "c": c}
        return pred


class F4_CoGating(nn.Module):
    """c' = c + gC⊙phiC(h), h' = h + gH⊙phiH(c); phi zero-init; head = validated concat head."""

    needs_triplets = False

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter_cb = make_adapter(768, D_MODEL, dropout)
        self.adapter_h = make_adapter(1024, D_MODEL, dropout)
        self.phi_c = zero_linear(D_MODEL, D_MODEL)
        self.phi_h = zero_linear(D_MODEL, D_MODEL)
        self.gate_c = nn.Linear(2 * D_MODEL, D_MODEL)
        self.gate_h = nn.Linear(2 * D_MODEL, D_MODEL)
        self.head = make_fusion_head(2 * D_MODEL, dropout)

    def forward(self, cb, hc, return_parts: bool = False):
        c = self.adapter_cb(cb)
        h = self.adapter_h(hc)
        ch = torch.cat([c, h], dim=-1)
        gc = torch.sigmoid(self.gate_c(ch))
        gh = torch.sigmoid(self.gate_h(ch))
        rc = self.phi_c(h)
        rh = self.phi_h(c)
        cp = c + gc * rc
        hp = h + gh * rh
        pred = self.head(torch.cat([cp, hp], dim=-1)).squeeze(-1)
        if return_parts:
            return pred, {"gate_c": gc, "gate_h": gh, "rc": rc, "rh": rh, "c": c, "h": h}
        return pred


def f0cap_hidden(target_params: int) -> int:
    """First-hidden width for F0-CAP so that total params ≈ target."""
    base = F0_Concat(hidden=256)
    fixed = count_params(base)["trainable"] - count_params(base.head)["trainable"]
    # head params = 512*H + H + H*128 + 128 + 129 = 641*H + 257
    return int(round((target_params - fixed - 257) / 641))


# name -> (constructor, batching)
def model_registry(cap_targets: dict[str, int] | None = None) -> dict[str, tuple[Any, str]]:
    reg = {
        "F0": (lambda d: F0_Concat(d), "row"),
        "F1": (lambda d: F1_BaselineState(d, centered=False), "row"),
        "F1C": (lambda d: F1_BaselineState(d, centered=True), "gene"),
        "F2": (lambda d: F2_FiLM(d), "row"),
        "F3": (lambda d: F3_GatedResidual(d), "row"),
        "F4": (lambda d: F4_CoGating(d), "row"),
        # batching controls (same architectures as F0/F1, gene-triplet batches like F1C)
        "F0_GB": (lambda d: F0_Concat(d), "gene"),
        "F1_GB": (lambda d: F1_BaselineState(d, centered=False), "gene"),
    }
    for tag, target in (cap_targets or {}).items():
        hid = f0cap_hidden(target)
        reg[f"F0CAP_{tag}"] = ((lambda d, hid=hid: F0_Concat(d, hidden=hid)), "row")
    return reg


# ----------------------------------------------------------------------------- train / predict
class Batcher:
    """Row batches reproduce the Phase-2A/2B DataLoader order exactly; gene batches keep triplets intact."""

    def __init__(self, mode: str, tr_rows: np.ndarray, trip_tr: np.ndarray, seed: int) -> None:
        self.mode = mode
        self.tr_rows = np.asarray(tr_rows, dtype=np.int64)
        self.trip_tr = trip_tr
        self.g = torch.Generator()
        self.g.manual_seed(seed)
        if mode == "row":
            self.loader = DataLoader(
                np.arange(len(self.tr_rows)), batch_size=int(TRAIN_CFG["batch_size"]), shuffle=True, generator=self.g, num_workers=0
            )
        self.n_triplet_checks = 0

    def epoch(self):
        if self.mode == "row":
            for pos in self.loader:
                yield self.tr_rows[pos.numpy()]
        else:
            order = torch.randperm(len(self.trip_tr), generator=self.g).numpy()
            for s in range(0, len(order), GENES_PER_BATCH):
                yield self.trip_tr[order[s : s + GENES_PER_BATCH]].reshape(-1)


@torch.no_grad()
def predict(model: nn.Module, Ct: torch.Tensor, Ht: torch.Tensor, rows: np.ndarray, batch_rows: int | None = None,
            return_parts: bool = False):
    """Predict for `rows` (flat row indices). Triplet models require rows ordered as complete gene triplets."""
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    if batch_rows is None:
        batch_rows = 510 if getattr(model, "needs_triplets", False) else 512
    if getattr(model, "needs_triplets", False) and len(rows) % 3:
        raise RuntimeError("triplet model needs rows in complete triplets")
    outs, parts = [], {}
    for s in range(0, len(rows), batch_rows):
        r = torch.from_numpy(rows[s : s + batch_rows]).to(Ct.device)
        if return_parts:
            p, d = model(Ct[r], Ht[r], return_parts=True)
            for k, v in d.items():
                parts.setdefault(k, []).append(v.detach().cpu().numpy().astype(np.float32))
        else:
            p = model(Ct[r], Ht[r])
        outs.append(p.detach().cpu().numpy().astype(np.float64))
    pred = np.concatenate(outs)
    if return_parts:
        return pred, {k: np.concatenate(v) for k, v in parts.items()}
    return pred


@torch.no_grad()
def predict_with_hicf(model, Ct, Ht, trip: np.ndarray, donor: np.ndarray | None = None, return_parts: bool = False):
    """Predict all rows in triplet order; HiCF for row i taken from row donor[i] (default: itself)."""
    rows = trip.reshape(-1)
    hrows = rows if donor is None else donor[rows]
    if donor is None:
        out = predict(model, Ct, Ht, rows, return_parts=return_parts)
    else:
        Hd = Ht[torch.from_numpy(hrows).to(Ht.device)]
        Cd = Ct[torch.from_numpy(rows).to(Ct.device)]
        out = predict(model, Cd, Hd, np.arange(len(rows)), return_parts=return_parts)
    N = int(trip.max()) + 1
    if return_parts:
        pred, parts = out
    else:
        pred, parts = out, None
    full = np.full(N, np.nan)
    full[rows] = pred
    if parts is not None:
        fp = {}
        for k, v in parts.items():
            arr = np.full((N,) + v.shape[1:], np.nan, dtype=np.float32)
            arr[rows] = v
            fp[k] = arr
        return full, fp
    return full


def train_model(model: nn.Module, batching: str, Ct: torch.Tensor, Ht: torch.Tensor, yt: torch.Tensor,
                y: np.ndarray, tr: np.ndarray, va: np.ndarray, trip_tr: np.ndarray, trip_va: np.ndarray,
                device: torch.device, seed: int) -> tuple[nn.Module, dict[str, Any]]:
    cfg = TRAIN_CFG
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    batcher = Batcher(batching, tr, trip_tr, seed)
    va_rows = trip_va.reshape(-1) if getattr(model, "needs_triplets", False) else np.asarray(va)
    best_val, best_state, best_epoch = float("inf"), None, -1
    patience = int(cfg["patience"])
    history: list[dict[str, float]] = []
    n_batches_checked = 0
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        running, n_seen = 0.0, 0
        for rows in batcher.epoch():
            if batching == "gene" and epoch == 1:
                assert len(rows) % 3 == 0
                n_batches_checked += 1
            r = torch.from_numpy(rows).to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(Ct[r], Ht[r])
            loss = torch.mean((pred - yt[r]) ** 2)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(rows)
            n_seen += len(rows)
        train_mse = running / max(n_seen, 1)
        pred_va = predict(model, Ct, Ht, va_rows)
        val_mse = float(mean_squared_error(y[va_rows], pred_va))
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": val_mse})
        if val_mse < best_val - 1e-12:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        if epoch == 1 or epoch % 20 == 0 or patience == 0:
            print(f"[seed={seed}] ep={epoch:03d} train={train_mse:.4f} val={val_mse:.4f} best={best_epoch}/{best_val:.4f} pat={patience}", flush=True)
        if patience <= 0:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    return model, {
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "epochs_run": len(history),
        "history": history,
        "param_counts": count_params(model),
        "module_params": module_param_counts(model),
        "batching": batching,
        "gene_batches_checked_epoch1": n_batches_checked,
    }
