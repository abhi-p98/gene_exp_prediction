"""Metric definitions. Formulas are those of experiments/phase3b_baseline_state_fusion/scripts/metrics_lib.py
(shared with Phase 3A/3E), generalised from the fixed 3-biosample panel to any panel of k >= 2 biosamples."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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


def per_gene_pearson(Y, P) -> np.ndarray:
    """Pearson over the k biosamples of each gene; NaN where observed or predicted values are constant within the gene."""
    yc, pc = center(Y), center(P)
    ok = (yc.std(1) > 1e-6) & (pc.std(1) > 1e-6)
    den = np.sqrt((yc * yc).sum(1) * (pc * pc).sum(1))
    return np.where(ok, (yc * pc).sum(1) / np.where(ok, den, 1.0), np.nan)


def decomposition(Y, P) -> dict[str, float]:
    """Y, P: [G, k]. total MSE = gene-mean MSE + state-deviation MSE (exact).
    state_dev_mse / within_gene_pearson / within_gene_spearman are the delta-expression metrics on
    delta_y = y - mean_gene(y) and delta_y_hat = y_hat - mean_gene(y_hat)."""
    gy, gp = Y.mean(1), P.mean(1)
    yc, pc = center(Y), center(P)
    yc2, pc2 = yc - yc.mean(0, keepdims=True), pc - pc.mean(0, keepdims=True)
    tot = float(((Y - P) ** 2).mean())
    gm = float(((gy - gp) ** 2).mean())
    sd = float(((yc - pc) ** 2).mean())
    pg = per_gene_pearson(Y, P)
    n_def = int(np.isfinite(pg).sum())
    return {
        "per_gene_pearson_mean": float(np.nanmean(pg)) if n_def else float("nan"),
        "per_gene_pearson_median": float(np.nanmedian(pg)) if n_def else float("nan"),
        "per_gene_pearson_n_defined": n_def,
        "per_gene_pearson_frac_defined": n_def / len(pg) if len(pg) else float("nan"),
        "gene_mean_mse": gm,
        "gene_mean_pearson": pear(gy, gp),
        "state_dev_mse": sd,
        "within_gene_pearson": pear(yc, pc),
        "within_gene_spearman": spear(yc, pc),
        "gene_specific_pearson": pear(yc2, pc2),
        "std_ratio_pred_obs_dev": float(pc.std() / yc.std()) if yc.std() > 0 else float("nan"),
        "total_mse": tot,
        "decomp_residual": tot - gm - sd,
    }


def pair_list(biosamples: list[str], anchor: list[str] | None = None) -> list[tuple[int, int]]:
    """All unordered pairs (panel order). If `anchor` is given, only pairs containing an anchor biosample, oriented anchor-first."""
    idx = list(combinations(range(len(biosamples)), 2))
    if not anchor:
        return idx
    out = []
    for a, b in idx:
        if biosamples[a] in anchor:
            out.append((a, b))
        elif biosamples[b] in anchor:
            out.append((b, a))
    return out


def pairwise(Y, P, biosamples: list[str], anchor: list[str] | None = None) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    dys, dps, dyc, dpc = [], [], [], []
    for a, b in pair_list(biosamples, anchor):
        dy, dp = Y[:, a] - Y[:, b], P[:, a] - P[:, b]
        m = metr(dy, dp)
        m.update({k: v for k, v in diracc(dy, dp).items() if k != "n"})
        for tn, thr, strict in THRESHOLDS:
            sel = np.abs(dy) > thr if strict else np.abs(dy) >= thr
            m[f"balanced_direction_acc|dy{tn}"] = diracc(dy[sel], dp[sel])["balanced_direction_acc"]
        out[f"{biosamples[a]}-{biosamples[b]}"] = m
        dys.append(dy), dps.append(dp), dyc.append(dy - dy.mean()), dpc.append(dp - dp.mean())
    if not dys:
        return out
    dy, dp = np.concatenate(dys), np.concatenate(dps)
    m = metr(dy, dp)
    m.update({k: v for k, v in diracc(dy, dp).items() if k != "n"})
    for tn, thr, strict in THRESHOLDS:
        sel = np.abs(dy) > thr if strict else np.abs(dy) >= thr
        m[f"balanced_direction_acc|dy{tn}"] = diracc(dy[sel], dp[sel])["balanced_direction_acc"]
    m["pearson_pair_centered"] = pear(np.concatenate(dyc), np.concatenate(dpc))
    out["aggregate"] = m
    return out


def gene_matrix(df: pd.DataFrame, biosamples: list[str], col: str) -> tuple[np.ndarray, np.ndarray]:
    """Pivot a per-gene prediction table to [G, k] (genes with every biosample present; sorted gene_id)."""
    w = df.pivot(index="gene_id", columns="biosample", values=col).reindex(columns=biosamples).dropna()
    return w.to_numpy(np.float64), w.index.to_numpy()


def _delta_block(dy: np.ndarray, dp: np.ndarray) -> dict[str, float]:
    m = metr(dy, dp)
    m.update({k: v for k, v in diracc(dy, dp).items() if k != "n"})
    for tn, thr, strict in THRESHOLDS:
        sel = np.abs(dy) > thr if strict else np.abs(dy) >= thr
        m[f"balanced_direction_acc|dy{tn}"] = diracc(dy[sel], dp[sel])["balanced_direction_acc"]
    return m


def split_metrics(pred: pd.DataFrame, eval_biosamples: list[str], heldout: list[str],
                  reference: list[str] | None = None) -> dict[str, Any]:
    """Metrics for one split of one unit (rows of `pred` belong to a single split).

    heldout_vs_reference (LOBO): delta_y = y_X - mean_{b in R} y_b and delta_y_hat = y_hat_X - mean_{b in R} y_hat_b for the held-out
    biosample X and the reference panel R (= the training biosamples). Observed values enter only as evaluation targets.
    f1c_parts (F1C / F1C_HES): mu_hat vs observed gene means; delta_hat (= r - mean_R r) vs observed y - mean_R y."""
    out: dict[str, Any] = {"absolute": {}, "state": None, "pairwise": None, "pairwise_heldout_vs_seen": None,
                           "heldout_vs_reference": None, "f1c_parts": None}
    groups: dict[str, pd.Series] = {"all": pred["biosample"].isin(eval_biosamples)}
    for b in eval_biosamples:
        groups[b] = pred["biosample"] == b
    if heldout:
        groups["heldout"] = pred["biosample"].isin(heldout)
        groups["seen"] = pred["biosample"].isin(eval_biosamples) & ~pred["biosample"].isin(heldout)
    for g, m in groups.items():
        sub = pred[m]
        if len(sub) >= 3:
            out["absolute"][g] = metr(sub["observed_y"], sub["predicted_y"])
    bs = [b for b in eval_biosamples if (pred["biosample"] == b).any()]
    if len(bs) >= 2:
        Y, genes = gene_matrix(pred, bs, "observed_y")
        P, genes_p = gene_matrix(pred, bs, "predicted_y")
        assert (genes == genes_p).all()
        out["state"] = {"biosamples": bs, "n_genes": int(len(genes)), **decomposition(Y, P)}
        out["pairwise"] = pairwise(Y, P, bs)
        if heldout:
            out["pairwise_heldout_vs_seen"] = pairwise(Y, P, bs, anchor=heldout)
        ref_cols = [j for j, b in enumerate(bs) if reference and b in reference]
        ho_cols = [j for j, b in enumerate(bs) if b in heldout]
        if ref_cols and ho_cols:
            ry, rp = Y[:, ref_cols].mean(1, keepdims=True), P[:, ref_cols].mean(1, keepdims=True)
            out["heldout_vs_reference"] = _delta_block((Y[:, ho_cols] - ry).ravel(), (P[:, ho_cols] - rp).ravel())
            out["heldout_vs_reference"]["n_genes"] = int(len(genes))
        if ref_cols and "mu_hat" in pred and pred["mu_hat"].notna().all():
            MU, _ = gene_matrix(pred, bs, "mu_hat")
            DH, _ = gene_matrix(pred, bs, "delta_hat")
            ry = Y[:, ref_cols].mean(1)
            fp = {"mu_vs_obs_reference_mean": metr(ry, MU[:, 0]), "mu_vs_obs_all_biosample_mean": metr(Y.mean(1), MU[:, 0]),
                  "delta_hat_vs_obs_delta_ref_all": metr((Y - ry[:, None]).ravel(), DH.ravel()),
                  "mu_constant_within_gene_max_range": float((MU.max(1) - MU.min(1)).max())}
            if ho_cols:
                fp["delta_hat_heldout_vs_obs_delta_ref"] = metr((Y[:, ho_cols] - ry[:, None]).ravel(), DH[:, ho_cols].ravel())
            out["f1c_parts"] = fp
    return out


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}/{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, key))
        elif isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            flat[key] = float(v)
    return flat
