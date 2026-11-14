"""Metric definitions shared with Phase 3A (same formulas)."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from paths import CELLS

PAIR_IDX = ((0, 1), (0, 2), (1, 2))
PAIR_NAMES = tuple(f"{CELLS[a]}-{CELLS[b]}" for a, b in PAIR_IDX)
THRESHOLDS = ((">0", 0.0, True), (">=0.25", 0.25, False), (">=0.5", 0.5, False), (">=1.0", 1.0, False))
TIE_EPS = 1e-6


def pear(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if len(a) < 3 or a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def spear(a, b) -> float:
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if len(a) < 3 or a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return pear(rankdata(a), rankdata(b))


def metr(t, p) -> dict[str, float]:
    t = np.asarray(t, np.float64).ravel()
    p = np.asarray(p, np.float64).ravel()
    e = t - p
    sst = ((t - t.mean()) ** 2).sum()
    return {
        "mse": float((e**2).mean()),
        "mae": float(np.abs(e).mean()),
        "r2": float(1 - (e**2).sum() / sst) if sst > 0 else float("nan"),
        "pearson": pear(t, p),
        "spearman": spear(t, p),
        "n": int(len(t)),
    }


def diracc(dy, dp) -> dict[str, float]:
    dy = np.asarray(dy).ravel()
    dp = np.asarray(dp).ravel()
    nz = dy != 0
    dy, dp = dy[nz], dp[nz]
    if len(dy) == 0:
        return {"n": 0, "direction_acc": float("nan"), "balanced_direction_acc": float("nan"), "n_pred_ties": 0}
    tie = np.abs(dp) < TIE_EPS
    ok = np.where(tie, 0.5, (np.sign(dp) == np.sign(dy)).astype(np.float64))
    pos, neg = dy > 0, dy < 0
    ba = 0.5 * (ok[pos].mean() + ok[neg].mean()) if pos.any() and neg.any() else float("nan")
    return {"n": int(len(dy)), "direction_acc": float(ok.mean()), "balanced_direction_acc": float(ba), "n_pred_ties": int(tie.sum())}


def center(A):
    return A - A.mean(axis=-1, keepdims=True)


def pairs(Y, P):
    return {n: (Y[:, a] - Y[:, b], P[:, a] - P[:, b]) for n, (a, b) in zip(PAIR_NAMES, PAIR_IDX)}


def decomposition(Y, P) -> dict[str, float]:
    gy, gp = Y.mean(1), P.mean(1)
    yc, pc = center(Y), center(P)
    yc2, pc2 = yc - yc.mean(0, keepdims=True), pc - pc.mean(0, keepdims=True)
    tot = float(((Y - P) ** 2).mean())
    gm = float(((gy - gp) ** 2).mean())
    sd = float(((yc - pc) ** 2).mean())
    return {
        "gene_mean_mse": gm,
        "gene_mean_pearson": pear(gy, gp),
        "state_dev_mse": sd,
        "within_gene_pearson": pear(yc, pc),
        "within_gene_spearman": spear(yc, pc),
        "gene_specific_pearson": pear(yc2, pc2),
        "std_ratio_pred_obs_dev": float(pc.std() / yc.std()),
        "total_mse": tot,
        "decomp_residual": tot - gm - sd,
    }


def pairwise(Y, P) -> dict[str, dict[str, float]]:
    out = {}
    dys, dps, dyc, dpc = [], [], [], []
    for n, (dy, dp) in pairs(Y, P).items():
        m = metr(dy, dp)
        m.update({k: v for k, v in diracc(dy, dp).items() if k != "n"})
        out[n] = m
        dys.append(dy), dps.append(dp), dyc.append(dy - dy.mean()), dpc.append(dp - dp.mean())
    dy, dp = np.concatenate(dys), np.concatenate(dps)
    m = metr(dy, dp)
    m.update({k: v for k, v in diracc(dy, dp).items() if k != "n"})
    m["pearson_pair_centered"] = pear(np.concatenate(dyc), np.concatenate(dpc))
    out["aggregate"] = m
    return out


def direction(Y, P) -> dict[tuple[str, str], dict[str, float]]:
    dd = pairs(Y, P)
    agg = (np.concatenate([v[0] for v in dd.values()]), np.concatenate([v[1] for v in dd.values()]))
    out = {}
    for name, (dy, dp) in list(dd.items()) + [("aggregate", agg)]:
        for tn, thr, strict in THRESHOLDS:
            sel = np.abs(dy) > thr if strict else np.abs(dy) >= thr
            out[(name, tn)] = diracc(dy[sel], dp[sel])
    return out
