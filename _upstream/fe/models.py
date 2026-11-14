"""Model families. Locked historical implementations are imported read-only; nothing here changes an architecture.

For F1C / F1C_HES with a 3-biosample training panel, training calls the locked phase3b `common.train_model` unchanged.
For other panel sizes k (LOBO: 2, mouse: 2) the only change is the centring group size and genes-per-batch
(floor(256/k), as written in F1C-LOCK-v1 `training.batching`); modules, initialisation and optimiser are identical.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

from .config import global_cfg, sha256_file

REPO = Path(global_cfg()["repo"])
EXP = REPO / "experiments"
LOCKED_FILES = {
    "phase3b_common": EXP / "phase3b_baseline_state_fusion/scripts/common.py",
    "phase3b_paths": EXP / "phase3b_baseline_state_fusion/scripts/paths.py",
    "phase4a_common": EXP / "chrombert_phase4a/scripts/phase4a_common.py",
    "phase4a_paths": EXP / "chrombert_phase4a/scripts/phase4a_paths.py",
    "phase3e_run_gpu": EXP / "phase3e_centered_dual_state/scripts/run_gpu.py",
    "phase3e_paths": EXP / "phase3e_centered_dual_state/scripts/p3e_paths.py",
    "phase3a_cb_common": EXP / "chrombert_phase3a/scripts/phase3a_common.py",
    "phase3b_metrics_lib": EXP / "phase3b_baseline_state_fusion/scripts/metrics_lib.py",
}
_L: dict[str, Any] = {}


def locked() -> dict[str, Any]:
    """Import the locked modules once (same sys.path order as Phase 3E: phase3b scripts win `common`/`paths`)."""
    if _L:
        return _L
    for p in (EXP / "chrombert_phase4a/scripts", EXP / "phase3b_baseline_state_fusion/scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import common as c3b  # noqa: E402
    import paths as c3b_paths  # noqa: E402
    import phase4a_common as p4  # noqa: E402

    spec = importlib.util.spec_from_file_location("p3e_run_gpu", LOCKED_FILES["phase3e_run_gpu"])
    p3e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p3e)
    assert Path(c3b.__file__).resolve() == LOCKED_FILES["phase3b_common"].resolve(), c3b.__file__
    _L.update(c3b=c3b, c3b_paths=c3b_paths, p4=p4, p3e=p3e)
    return _L


def locked_hashes() -> dict[str, str]:
    return {k: sha256_file(p) for k, p in LOCKED_FILES.items()}


def center_groups(v: torch.Tensor, k: int) -> torch.Tensor:
    g = v.view(-1, k)
    return (g - g.mean(dim=1, keepdim=True)).reshape(-1)


def panel_classes():
    L = locked()
    c3b, p3e = L["c3b"], L["p3e"]

    class F1CPanel(c3b.F1_BaselineState):
        """F1_BaselineState(centered=True) with centring over panels of k rows."""

        def __init__(self, dropout: float, k: int) -> None:
            super().__init__(dropout, centered=True)
            self.k = k

        def forward(self, cb, hc, return_parts: bool = False):
            c = self.adapter_cb(cb)
            h = self.adapter_h(hc)
            mu = self.mu_head(c).squeeze(-1)
            delta = self.state_head(torch.cat([c, h], dim=-1)).squeeze(-1)
            if delta.shape[0] % self.k:
                raise RuntimeError(f"F1C requires complete {self.k}-biosample groups in each batch")
            used = center_groups(delta, self.k)
            pred = mu + used
            return (pred, {"mu": mu, "delta_raw": delta, "delta_used": used}) if return_parts else pred

    class F1CHESPanel(p3e.F1C_HES):
        """Phase 3E F1C_HES with centring over panels of k rows."""

        def __init__(self, dropout: float, k: int) -> None:
            super().__init__(dropout)
            self.k = k

        def forward(self, cb, hx, return_parts: bool = False, zero_h: bool = False, zero_e: bool = False):
            c = self.adapter_cb(cb)
            h = self.adapter_h(hx[:, : p3e.H_DIM])
            e = self.adapter_es(hx[:, p3e.H_DIM:])
            if zero_h:
                h = torch.zeros_like(h)
            if zero_e:
                e = torch.zeros_like(e)
            mu = self.mu_head(c).squeeze(-1)
            r = self.state_head(torch.cat([c, h, e], dim=-1)).squeeze(-1)
            if r.shape[0] % self.k:
                raise RuntimeError(f"F1C_HES requires complete {self.k}-biosample groups in each batch")
            delta = center_groups(r, self.k)
            pred = mu + delta
            return (pred, {"mu": mu, "r": r, "delta": delta}) if return_parts else pred

    return F1CPanel, F1CHESPanel


@torch.no_grad()
def _predict_grouped(model, Ct, Xt, rows: np.ndarray, k: int) -> np.ndarray:
    model.eval()
    b = (512 // k) * k
    out = []
    for s in range(0, len(rows), b):
        r = torch.from_numpy(rows[s:s + b]).to(Ct.device)
        out.append(model(Ct[r], Xt[r]).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def train_grouped(model, k: int, Ct, Xt, yt, y, grp_tr: np.ndarray, grp_va: np.ndarray, device, seed: int,
                  max_epochs: int | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """phase3b common.train_model (batching='gene') with group size k and floor(256/k) genes per batch."""
    L = locked()
    c3b, cfg = L["c3b"], L["c3b_paths"].TRAIN_CFG
    genes_per_batch = int(cfg["batch_size"]) // k
    c3b.set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    gen = torch.Generator()
    gen.manual_seed(seed)
    va_rows = grp_va.reshape(-1)
    best_val, best_state, best_epoch = float("inf"), None, -1
    patience = int(cfg["patience"])
    history = []
    for epoch in range(1, int(max_epochs or cfg["max_epochs"]) + 1):
        model.train()
        running, n_seen = 0.0, 0
        order = torch.randperm(len(grp_tr), generator=gen).numpy()
        for s in range(0, len(order), genes_per_batch):
            rows = grp_tr[order[s:s + genes_per_batch]].reshape(-1)
            r = torch.from_numpy(rows).to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(Ct[r], Xt[r]) - yt[r]) ** 2)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(rows)
            n_seen += len(rows)
        val_mse = float(mean_squared_error(y[va_rows], _predict_grouped(model, Ct, Xt, va_rows, k)))
        history.append({"epoch": epoch, "train_mse": running / max(n_seen, 1), "validation_mse": val_mse})
        if val_mse < best_val - 1e-12:
            best_val, best_epoch = val_mse, epoch
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        if patience <= 0:
            break
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"best_epoch": best_epoch, "best_validation_mse": best_val, "epochs_run": len(history), "history": history,
                   "batching": f"gene-grouped k={k}, genes_per_batch={genes_per_batch}", "trainer": "fe.models.train_grouped"}


@torch.no_grad()
def f1c_raw_parts(model, family: str, Ct, Xt, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uncentred (mu, r) per row; centring against a reference panel is applied by the caller."""
    L = locked()
    model.eval()
    mus, rs = [], []
    for s in range(0, len(rows), 1024):
        r = torch.from_numpy(rows[s:s + 1024]).to(Ct.device)
        c = model.adapter_cb(Ct[r])
        x = Xt[r]
        if family == "f1c":
            z = torch.cat([c, model.adapter_h(x)], dim=-1)
        else:
            H = L["p3e"].H_DIM
            z = torch.cat([c, model.adapter_h(x[:, :H]), model.adapter_es(x[:, H:])], dim=-1)
        mus.append(model.mu_head(c).squeeze(-1).cpu().numpy().astype(np.float64))
        rs.append(model.state_head(z).squeeze(-1).cpu().numpy().astype(np.float64))
    return np.concatenate(mus), np.concatenate(rs)


def count_trainable(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def fit(family: str, inputs: list[str], fd, seed: int, device) -> dict[str, Any]:
    """Train one model on one fold. Returns model, training info and a predict(rows) -> dict closure."""
    L = locked()
    c3b, p4 = L["c3b"], L["p4"]
    dropout = float(L["c3b_paths"].TRAIN_CFG["dropout"])
    y = fd.y
    tr, va = fd.tr, fd.va

    if family == "concat_mlp":
        X = np.concatenate([fd.scaled(k) for k in inputs], axis=1).astype(np.float32)
        p4.set_seed(seed)
        m = p4.ConcatMLP(in_dim=X.shape[1], dropout=float(p4.TRAIN_CFG["dropout"]))
        m, ep, vm = p4.train_flat(m, X, y, tr, va, device, seed)
        info = {"best_epoch": ep, "best_validation_mse": vm, "trainer": "phase4a_common.train_flat", "in_dim": int(X.shape[1])}

        def predict(rows):
            return {"predicted_y": p4.predict_flat(m, X[rows], device).astype(np.float64)}

    elif family == "gated_es":
        C, E = fd.scaled("C"), fd.scaled("E")
        p4.set_seed(seed)
        m = p4.CondGated(mix_dim=E.shape[1], dropout=dropout)
        m, ep, vm = p4.train_pair(m, C, E, y, tr, va, device, seed)
        info = {"best_epoch": ep, "best_validation_mse": vm, "trainer": "phase4a_common.train_pair"}

        def predict(rows):
            return {"predicted_y": p4.predict_pair(m, C[rows], E[rows], device).astype(np.float64)}

    elif family in ("f1c", "f1c_hes"):
        if getattr(fd, "cross_species", False):
            raise RuntimeError(f"{family}: cross-species inference needs a target-domain centring panel (not supported by F1C-LOCK-v1)")
        k = fd.k_train
        if k < 2:
            raise RuntimeError(f"{family}: training panel of {k} biosample(s) -> centred state term is identically zero (F1C-LOCK-v1: unsupported)")
        C = fd.scaled("C")
        X = fd.scaled("H_row15") if family == "f1c" else np.concatenate([fd.scaled("H_row15"), fd.scaled("E")], axis=1)
        Ct, Xt = torch.from_numpy(C).to(device), torch.from_numpy(np.ascontiguousarray(X)).to(device)
        yt = torch.from_numpy(y.astype(np.float32)).to(device)
        if k == 3:
            c3b.set_seed(seed)
            m = c3b.F1_BaselineState(dropout, centered=True) if family == "f1c" else L["p3e"].F1C_HES(dropout)
            m, info = c3b.train_model(m, "gene", Ct, Xt, yt, y, tr, va, fd.grp_tr, fd.grp_va, device, seed)
            info = {kk: v for kk, v in info.items() if kk != "module_params"}
            info["trainer"] = "phase3b common.train_model (locked, gene triplets)"
        else:
            F1CPanel, F1CHESPanel = panel_classes()
            c3b.set_seed(seed)
            m = F1CPanel(dropout, k) if family == "f1c" else F1CHESPanel(dropout, k)
            m, info = train_grouped(m, k, Ct, Xt, yt, y, fd.grp_tr, fd.grp_va, device, seed)

        def predict(rows):
            mu, r = f1c_raw_parts(m, family, Ct, Xt, rows)
            return {"mu_hat": mu, "r_hat": r}

    elif family == "f0_concat":
        C, H = fd.scaled("C"), fd.scaled("H_row15")
        Ct, Ht = torch.from_numpy(C).to(device), torch.from_numpy(H).to(device)
        yt = torch.from_numpy(y.astype(np.float32)).to(device)
        c3b.set_seed(seed)
        m = c3b.F0_Concat(dropout)
        m, info = c3b.train_model(m, "row", Ct, Ht, yt, y, tr, va, fd.grp_tr, fd.grp_va, device, seed)
        info = {kk: v for kk, v in info.items() if kk != "module_params"}
        info["trainer"] = "phase3b common.train_model (locked, row batches)"

        def predict(rows):
            return {"predicted_y": c3b.predict(m, Ct, Ht, rows)}

    else:
        raise KeyError(family)

    info["trainable_params"] = count_trainable(m)
    return {"model": m, "info": info, "predict": predict}
