"""Step 6: in-silico CRISPRi of K562 enhancer-gene pairs (EPCrisprBenchmark training set), v2 architecture.

For each tested element that overlaps its gene's E window (TSS bin +- 125 kb):
  - set ATAC and DNase to 0 over the element (the 100 bp bins it overlaps) - see silence.py:
      E: recomputed with the K562 E-S encoder;  C: recomputed with the K562 AccessAdapter
      (C only changes when the element is within ~5 kb of the gene's ChromBERT region),
  - standardise with the trained model's own train-row scalers, predict, compare to the unsilenced prediction.
Main result = both assays silenced ("both"); "atac_only" and "dnase_only" zero just one assay
(in both C and E) to show which assay carries the response.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from common import CRISPR_CELL, CRISPR_TSV, EXP, FOLD, N_BINS_ARM, RESULTS, tss_window
from ge_gates.data.folds import build_fold
from ge_gates.data.scaling import scaled_arrays
from ge_gates.models.registry import make_model, predict
from ge_gates.paths import get_paths, output_dir
from mixhic_epi import raw_arms
from silence import Silencer, predict_all

MODELS = ("GES_SCALAR_C_E", "SG_HE_C", "SG_CE_H")


def split_of(chrom: str, exp: dict) -> str:
    s = exp["splits"]
    if chrom in s["train_chromosomes"]:
        return "train"
    if chrom in s["validation_chromosomes"]:
        return "validation"
    for k, cs in s["eval"].items():
        if chrom in cs:
            return k
    return "unseen_chrX" if chrom == "chrX" else "unused"


def trained_units(model: str) -> list[tuple[int, Path]]:
    base = output_dir() / "runs" / model / EXP / FOLD
    out = []
    for done in sorted(base.glob("*/seed_*/DONE.json")):
        seed = int(done.parent.name.split("_")[1])
        att = sorted(done.parent.glob("attempt_*/model.pt"))[-1]
        out.append((seed, att))
    return out


def pairs_in_window(meta: pd.DataFrame) -> pd.DataFrame:
    """CRISPRi pairs this store can score.

    THE 3-CELL DIFFERENCE. The store holds one row per (gene, cell), so gene_id appears three times
    and a gene_id -> row lookup over the whole meta is ambiguous. The benchmark is K562-only, so we
    restrict to the K562 block first; `row` stays the GLOBAL store row, which is what indexes the
    feature arrays. Everything downstream -- the window, the silencing, the effect-size formula -- is untouched.
    """
    assert (meta["row"].to_numpy() == np.arange(len(meta))).all(), \
        "meta.row must equal its positional index for .iloc[row] lookups below"
    k = meta[meta["biosample"] == CRISPR_CELL]
    assert k["gene_id"].is_unique, f"{CRISPR_CELL} rows are not one per gene"
    print(f"store rows {len(meta)} ({meta.biosample.nunique()} cells); "
          f"{CRISPR_CELL} block = {len(k)} genes, global rows {int(k.row.min())}-{int(k.row.max())}")

    d = pd.read_csv(CRISPR_TSV, sep="\t")
    row_of = pd.Series(k["row"].to_numpy(), index=k["gene_id"].to_numpy())
    tss_of = pd.Series(k["tss"].to_numpy(), index=k["gene_id"].to_numpy())
    d = d[d["measuredGeneEnsemblId"].isin(row_of.index)].copy()
    d["row"] = row_of.loc[d["measuredGeneEnsemblId"]].to_numpy()
    d["model_tss"] = tss_of.loc[d["measuredGeneEnsemblId"]].to_numpy()
    d["tss_mismatch_bp"] = (d["model_tss"] - d["startTSS"]).abs()
    w = np.array([tss_window(t)[1] for t in d["model_tss"]])
    d["b0"] = np.floor((d["chromStart"] - w) / 100).astype(int).clip(0, N_BINS_ARM)
    d["b1"] = np.ceil((d["chromEnd"] - w) / 100).astype(int).clip(0, N_BINS_ARM)
    d["in_window"] = d["b1"] > d["b0"]
    d["dist_model_tss"] = ((d["chromStart"] + d["chromEnd"]) // 2 - d["model_tss"]).abs()
    print(f"pairs with gene in store: {len(d)}; in window: {int(d.in_window.sum())}; "
          f"regulated in window: {int((d.in_window & d.Regulated).sum())}; "
          f"TSS mismatch >5kb (excluded): {int((d.tss_mismatch_bp > 5000).sum())}")
    return d[d["in_window"] & (d["tss_mismatch_bp"] <= 5000)].reset_index(drop=True)


def score(df: pd.DataFrame, col: str) -> dict:
    """Higher score = predicted stronger repression. Ground truth = Regulated."""
    y = df["Regulated"].astype(bool).to_numpy()
    s = df[col].to_numpy()
    out = {"n": int(len(df)), "n_regulated": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
        out["auprc_chance"] = float(y.mean())
        out["mwu_p_regulated_gt_not"] = float(mannwhitneyu(s[y], s[~y], alternative="greater").pvalue)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    get_paths(reload=True)
    device = torch.device(args.device)
    RESULTS.mkdir(parents=True, exist_ok=True)

    fd = build_fold(EXP, FOLD, "final", unseal_final=True, need=("C", "H_center", "E"))
    arrays = scaled_arrays(fd)
    meta = fd.meta
    pairs = pairs_in_window(meta)

    # --- silenced C and E for every pair (model-independent) ---
    gene_rows = np.unique(pairs["row"].to_numpy())
    gmeta = meta.iloc[gene_rows].rename(columns={"chromosome": "chrom"}).reset_index(drop=True)
    arms, valid = raw_arms(gmeta)
    assert valid.all()
    pos = {r: i for i, r in enumerate(gene_rows)}
    rows = pairs["row"].to_numpy()
    pair_arms = arms[[pos[r] for r in rows]]
    spans = [[(int(b0), int(b1))] for b0, b1 in zip(pairs["b0"], pairs["b1"])]
    pairs["removed_atac"] = [pair_arms[i, b0:b1, 0].sum() for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1))]
    pairs["removed_dnase"] = [pair_arms[i, b0:b1, 1].sum() for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1))]

    sil = Silencer(fd, device)
    check = sil.baseline_check(gene_rows, arms)
    print(json.dumps(check), flush=True)
    assert check["E_recompute_max_abs_diff"] < 1e-3 and check["C_recompute_max_abs_diff"] < 1e-3, check
    S = sil.inputs(rows, pair_arms, spans)
    Sa = sil.inputs(rows, pair_arms, spans, assays=("atac",))
    Sd = sil.inputs(rows, pair_arms, spans, assays=("dnase",))
    B = sil.inputs(rows, pair_arms, [[] for _ in rows])
    pairs["c_changed"] = (np.abs(S["atac_feats"] - B["atac_feats"]).max(1) > 0) | (np.abs(S["dnase_feats"] - B["dnase_feats"]).max(1) > 0)
    pairs["E_shift_l2"] = np.linalg.norm(S["E_raw"] - B["E_raw"], axis=1)
    pairs["C_shift_l2"] = np.linalg.norm(S["C_raw"] - B["C_raw"], axis=1)
    print(f"pairs whose silencing reaches C (element within ~5 kb of the gene's region): "
          f"{int(pairs.c_changed.sum())}/{len(pairs)}", flush=True)

    base_arrays = {k: arrays[k][rows] for k in ("C", "H", "E")}
    variants = {"both": {**base_arrays, "C": S["C"], "E": S["E"]},
                "atac_only": {**base_arrays, "C": Sa["C"], "E": Sa["E"]},
                "dnase_only": {**base_arrays, "C": Sd["C"], "E": Sd["E"]}}
    pr = predict_all(args.models, trained_units, make_model, predict, base_arrays, variants, device)
    keep = ["name", "measuredGeneSymbol", "measuredGeneEnsemblId", "chrom", "chromStart", "chromEnd",
            "Regulated", "Significant", "EffectSize", "Dataset", "dist_model_tss", "removed_atac", "removed_dnase",
            "E_shift_l2", "C_shift_l2", "c_changed", "row"]
    frames = [pr.merge(pairs[keep].reset_index(drop=True), left_on="test", right_index=True)]
    for (m, sd), g in pr.groupby(["model", "seed"]):
        print(f"{m} seed {sd}: mean delta both={np.mean(g.pred_both - g.pred_base):+.4f} "
              f"atac_only={np.mean(g.pred_atac_only - g.pred_base):+.4f} dnase_only={np.mean(g.pred_dnase_only - g.pred_base):+.4f}", flush=True)
    recompute_err = check
    P = pd.concat(frames, ignore_index=True)
    P["pred_pert"] = P["pred_both"]
    P["delta_log2"] = P["pred_pert"] - P["pred_base"]
    P["delta_log2_atac_only"] = P["pred_atac_only"] - P["pred_base"]
    P["delta_log2_dnase_only"] = P["pred_dnase_only"] - P["pred_base"]
    for v in ("atac_only", "dnase_only"):
        P[f"pred_effect_{v}"] = (2 ** P[f"pred_{v}"] - 1).clip(lower=0) / (2 ** P["pred_base"] - 1).clip(lower=1e-6) - 1
    # predicted fractional change in TPM, comparable to EffectSize
    P["pred_effect"] = (2 ** P["pred_pert"] - 1).clip(lower=0) / (2 ** P["pred_base"] - 1).clip(lower=1e-6) - 1
    P["split"] = [split_of(c, fd.exp) for c in P["chrom"]]
    P.to_parquet(RESULTS / "perturbation_predictions.parquet", index=False)

    # seed-averaged per pair
    A = (P.groupby(["model", "name", "measuredGeneSymbol"], as_index=False)
           .agg(delta_log2=("delta_log2", "mean"), pred_effect=("pred_effect", "mean"),
                delta_log2_atac_only=("delta_log2_atac_only", "mean"), delta_log2_dnase_only=("delta_log2_dnase_only", "mean"),
                pred_effect_atac_only=("pred_effect_atac_only", "mean"), pred_effect_dnase_only=("pred_effect_dnase_only", "mean"),
                c_changed=("c_changed", "first"),
                pred_base=("pred_base", "mean"), Regulated=("Regulated", "first"),
                EffectSize=("EffectSize", "first"), dist=("dist_model_tss", "first"),
                removed_dnase=("removed_dnase", "first"), removed_atac=("removed_atac", "first"),
                split=("split", "first"), n_seeds=("seed", "nunique")))
    A["repression"] = -A["delta_log2"]
    A["baseline_distance"] = -A["dist"].astype(float)
    A["baseline_access_over_dist"] = (A["removed_dnase"] + A["removed_atac"]) / (A["dist"] + 5000.0)
    A.to_csv(RESULTS / "perturbation_pairs_seedmean.tsv", sep="\t", index=False)

    summary: dict = {"n_pairs_scored": int(len(pairs)), "recompute_check": recompute_err,
                     "n_pairs_reaching_C": int(pairs.c_changed.sum()),
                     "n_regulated_reaching_C": int((pairs.c_changed & pairs.Regulated).sum()), "models": {}}
    one = A[A["model"] == A["model"].iloc[0]]
    summary["baselines"] = {"distance": score(one, "baseline_distance"),
                            "accessibility_over_distance": score(one, "baseline_access_over_dist")}
    for m, sub in A.groupby("model"):
        reg = sub[sub["Regulated"]]
        rho = spearmanr(reg["pred_effect"], reg["EffectSize"])
        summary["models"][m] = {
            "n_seeds": int(sub["n_seeds"].max()),
            "all_pairs": score(sub, "repression"),
            "atac_only": score(sub.assign(r=-sub["delta_log2_atac_only"]), "r"),
            "dnase_only": score(sub.assign(r=-sub["delta_log2_dnase_only"]), "r"),
            "median_abs_delta_log2": {v: float(sub[c].abs().median()) for v, c in (
                ("both", "delta_log2"), ("atac_only", "delta_log2_atac_only"), ("dnase_only", "delta_log2_dnase_only"))},
            "frac_regulated_predicted_down_atac_only": float((reg["delta_log2_atac_only"] < 0).mean()),
            "frac_regulated_predicted_down_dnase_only": float((reg["delta_log2_dnase_only"] < 0).mean()),
            "by_split": {s: score(g, "repression") for s, g in sub.groupby("split")},
            "mean_delta_log2_regulated": float(reg["delta_log2"].mean()),
            "mean_delta_log2_not_regulated": float(sub[~sub["Regulated"]]["delta_log2"].mean()),
            "frac_regulated_predicted_down": float((reg["delta_log2"] < 0).mean()),
            "spearman_pred_vs_measured_effect_regulated": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
            "median_pred_effect_regulated": float(reg["pred_effect"].median()),
            "median_measured_effect_regulated": float(reg["EffectSize"].median()),
        }
    (RESULTS / "perturbation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
