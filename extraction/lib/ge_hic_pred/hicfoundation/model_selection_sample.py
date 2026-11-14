"""HiCFoundation model-selection sample (UNIQUE_5KB loci, all conditions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ge_hic_pred.constants import REPO_ROOT, repo_path
from ge_hic_pred.splits import TEST_CHROMS, VAL_CHROMS

DEFAULT_SEED = 17
DEFAULT_N_LOCI = 1000
SPLIT_TARGETS = {"train": 0.60, "val": 0.20, "test": 0.20}


def _eligible_unique_loci(labels: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """UNIQUE_5KB loci with non-missing labels in all conditions."""
    unique_genes = labels[labels["is_unique_5kb"]].copy()
    conditions = sorted(unique_genes["condition_id"].unique())

    valid_genes: set[str] = set()
    for gid, grp in unique_genes.groupby("gene_id"):
        if len(grp) != len(conditions):
            continue
        if (grp["label_status"] == "missing_quantification").any():
            continue
        valid_genes.add(gid)

    elig = unique_genes[unique_genes["gene_id"].isin(valid_genes)].drop_duplicates("gene_id")
    locus_ids = set(elig["locus_id"])
    return manifest[manifest["locus_id"].isin(locus_ids) & manifest["is_unique_5kb"]].copy()


def build_model_selection_sample(
    labels: pd.DataFrame,
    manifest: pd.DataFrame,
    n_loci: int = DEFAULT_N_LOCI,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """
    Deterministic UNIQUE_5KB locus sample stratified by chromosome split.

    Returns gene × condition rows for selected loci (all 4 conditions).
    """
    pool = _eligible_unique_loci(labels, manifest)
    if pool.empty:
        raise ValueError("No eligible UNIQUE_5KB loci with complete labels")

    n_loci = min(n_loci, len(pool))
    parts: list[pd.DataFrame] = []

    for split_name, frac in SPLIT_TARGETS.items():
        sub = pool[pool["split"] == split_name]
        if sub.empty:
            continue
        n_take = max(1, int(round(n_loci * frac)))
        n_take = min(n_take, len(sub))
        parts.append(sub.sample(n=n_take, random_state=seed + hash(split_name) % 10_000))

    selected = pd.concat(parts, ignore_index=True).drop_duplicates("locus_id")
    if len(selected) < n_loci:
        remainder = pool[~pool["locus_id"].isin(selected["locus_id"])]
        need = n_loci - len(selected)
        if need > 0 and not remainder.empty:
            selected = pd.concat(
                [selected, remainder.sample(n=min(need, len(remainder)), random_state=seed)],
                ignore_index=True,
            )
    elif len(selected) > n_loci:
        selected = selected.sample(n=n_loci, random_state=seed)

    selected = selected.sort_values(["chr", "bin5"]).reset_index(drop=True)
    locus_ids = set(selected["locus_id"])
    out = labels[labels["locus_id"].isin(locus_ids)].copy()
    return out.sort_values(["locus_id", "condition_id"]).reset_index(drop=True)


def model_selection_summary(sample: pd.DataFrame, selected_loci: pd.DataFrame) -> dict[str, Any]:
    return {
        "seed": DEFAULT_SEED,
        "n_loci": int(selected_loci["locus_id"].nunique()),
        "n_rows": int(len(sample)),
        "n_conditions": int(sample["condition_id"].nunique()),
        "n_genes": int(sample["gene_id"].nunique()),
        "by_split": selected_loci["split"].value_counts().to_dict(),
        "by_chromosome": selected_loci.groupby("chr").size().to_dict(),
        "by_label_status": sample["label_status"].value_counts().to_dict(),
        "n_observed_zero": int((sample["label_status"] == "observed_zero").sum()),
        "n_observed_positive": int((sample["label_status"] == "observed_positive").sum()),
        "n_val_chrom": int(selected_loci["chr"].isin(VAL_CHROMS).sum()),
        "n_test_chrom": int(selected_loci["chr"].isin(TEST_CHROMS).sum()),
        "locus_ids": selected_loci["locus_id"].tolist(),
        "purpose": "HiCFoundation window/pooling model-selection (not engineering sample)",
    }


def save_model_selection_sample(
    labels: pd.DataFrame | None = None,
    manifest_path: Path | None = None,
    out_parquet: Path | None = None,
    out_summary: Path | None = None,
    n_loci: int = DEFAULT_N_LOCI,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if labels is None:
        labels = pd.read_parquet(REPO_ROOT / "indices/human/candidate_labels.parquet")
    manifest = pd.read_parquet(
        manifest_path or repo_path("indices/human/hicfoundation_locus_manifest_full.parquet")
    )
    pool = _eligible_unique_loci(labels, manifest)
    n_loci = min(n_loci, len(pool))

    sample = build_model_selection_sample(labels, manifest, n_loci=n_loci, seed=seed)
    selected_loci = manifest[
        manifest["locus_id"].isin(sample["locus_id"].unique())
    ].drop_duplicates("locus_id").sort_values(["chr", "bin5"])

    summary = model_selection_summary(sample, selected_loci)
    summary["seed"] = seed
    summary["n_loci_requested"] = n_loci

    out_parquet = out_parquet or REPO_ROOT / "indices/human/hicfoundation_model_selection_sample.parquet"
    out_summary = out_summary or REPO_ROOT / "indices/human/hicfoundation_model_selection_sample.summary.json"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out_parquet, index=False)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    return sample, selected_loci, summary
