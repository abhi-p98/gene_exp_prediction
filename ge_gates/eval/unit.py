"""Prediction table + metrics for one trained unit (from verified fe/unit.py)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ge_gates.data.config import Unit
from ge_gates.eval import metrics as M

PRED_COLUMNS = [
    "experiment", "model", "seed", "species", "species_train", "train_biosamples", "heldout_biosample",
    "biosample", "biosample_role", "split", "fold", "direction", "gene_id", "gene_symbol", "chromosome", "tss",
    "observed_y", "predicted_y", "observed_delta_y", "predicted_delta_y", "observed_delta_ref_y", "predicted_delta_ref_y",
    "mu_hat", "r_hat", "delta_hat", "ortholog_id",
]


def _deltas(df: pd.DataFrame, col: str) -> np.ndarray:
    return (df[col] - df.groupby(["split", "gene_id"])[col].transform("mean")).to_numpy()


def _deltas_ref(df: pd.DataFrame, col: str, reference: list[str]) -> np.ndarray:
    if not reference:
        return np.full(len(df), np.nan)
    ref_mean = df[df["biosample"].isin(reference)].groupby(["split", "gene_id"])[col].mean().rename("_ref")
    m = df[["split", "gene_id"]].join(ref_mean, on=["split", "gene_id"])["_ref"]
    return (df[col] - m).to_numpy()


def build_predictions(u: Unit, fd, fitted, family: str) -> pd.DataFrame:
    meta = fd.meta
    fold = fd.fold
    heldout = set(fold["heldout_biosamples"])
    split_sets = [("validation", fd.grp_va, fold["validation_biosamples"])]
    split_sets += [(s, g, fold["eval_biosamples"]) for s, g in fd.eval_grp.items()]
    frames = []
    for split, grp, bios in split_sets:
        rows = grp.reshape(-1)
        out = fitted["predict"](rows)
        f = pd.DataFrame({"row": rows})
        if family in ("f1c", "f1c_hes"):
            mu = out["mu_hat"].reshape(grp.shape)
            r = out["r_hat"].reshape(grp.shape)
            ref_cols = [j for j, b in enumerate(bios) if b in fold["reference_panel"]]
            if not ref_cols:
                raise RuntimeError(
                    f"reference panel {fold['reference_panel']} absent from split {split} biosamples {bios}"
                )
            delta = r - r[:, ref_cols].mean(axis=1, keepdims=True)
            f["mu_hat"], f["r_hat"], f["delta_hat"] = mu.reshape(-1), r.reshape(-1), delta.reshape(-1)
            f["predicted_y"] = (mu + delta).reshape(-1)
        else:
            f["predicted_y"] = out["predicted_y"]
            f["mu_hat"] = f["r_hat"] = f["delta_hat"] = np.nan
        f["split"] = split
        frames.append(f)
    P = pd.concat(frames, ignore_index=True)
    m = meta.iloc[P["row"].to_numpy()].reset_index(drop=True)
    P = pd.concat(
        [P.reset_index(drop=True), m[["gene_id", "gene_symbol", "chromosome", "tss", "biosample", "species", "ortholog_id"]]],
        axis=1,
    )
    P["observed_y"] = fd.y[P["row"].to_numpy()]
    if not np.isfinite(P["observed_y"]).all() or not np.isfinite(P["predicted_y"]).all():
        raise RuntimeError("non-finite observed/predicted values (sealed row leaked into prediction set?)")
    P["observed_delta_y"] = _deltas(P, "observed_y")
    P["predicted_delta_y"] = _deltas(P, "predicted_y")
    P["observed_delta_ref_y"] = _deltas_ref(P, "observed_y", fold["reference_panel"])
    P["predicted_delta_ref_y"] = _deltas_ref(P, "predicted_y", fold["reference_panel"])
    P["train_biosamples"] = "+".join(fold["train_biosamples"])
    P["heldout_biosample"] = "+".join(fold["heldout_biosamples"])
    P["biosample_role"] = np.where(
        P["biosample"].isin(heldout),
        "heldout",
        np.where(P["biosample"].isin(fold["train_biosamples"]), "train_panel", "eval_only"),
    )
    P["experiment"], P["model"], P["seed"], P["fold"] = u.experiment, u.model, u.seed, u.fold
    P["direction"], P["species_train"] = fold["direction"], fd.exp["species_train"]
    return P[PRED_COLUMNS + ["row"]]


def unit_metrics(u: Unit, fd, P: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any]:
    fold = fd.fold
    out: dict[str, Any] = {"unit": u.to_row(), "splits": {}, "sanity": {}}
    for split, sub in P.groupby("split", sort=False):
        bios = fold["validation_biosamples"] if split == "validation" else fold["eval_biosamples"]
        ref = fold["reference_panel"]
        out["splits"][split] = M.split_metrics(
            sub, bios, fold["heldout_biosamples"] if split != "validation" else [], ref
        )
        if split != "validation":
            for ch, subc in sub.groupby("chromosome", sort=True):
                out["splits"][f"{split}|{ch}"] = M.split_metrics(subc, bios, fold["heldout_biosamples"], ref)
    va = P[P["split"] == "validation"]
    vm = float(((va["observed_y"] - va["predicted_y"]) ** 2).mean())
    out["sanity"]["validation_mse_recomputed"] = vm
    out["sanity"]["validation_mse_training"] = float(info["best_validation_mse"])
    out["sanity"]["validation_mse_abs_diff"] = abs(vm - float(info["best_validation_mse"]))
    return out
