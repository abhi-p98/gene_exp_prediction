#!/usr/bin/env python3
"""Build versioned E3A-CB-COMMON cohort from Phase-1 unique ChromBERT mappings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_paths import (
    COHORT_DIR,
    DIAG,
    E3A_HUMAN,
    E4A_HUMAN,
    MAPPING,
    TEST_CHROMS,
    VAL_CHROM,
)


def assign_split(chrom: str) -> str:
    if chrom == VAL_CHROM:
        return "validation"
    if chrom in TEST_CHROMS:
        return "test"
    # remaining numeric autosomes
    if chrom.startswith("chr") and chrom[3:].isdigit():
        return "train"
    return "excluded"


def main() -> None:
    COHORT_DIR.mkdir(parents=True, exist_ok=True)
    DIAG.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_parquet(MAPPING)
    unique_genes = mapping.loc[mapping["mapping_status"] == "unique", "gene_id"].astype(str)
    unique_set = set(unique_genes.tolist())
    assert unique_genes.is_unique

    meta3 = pd.read_parquet(E3A_HUMAN / "metadata_primary.parquet").reset_index(drop=True)
    meta4 = pd.read_parquet(E4A_HUMAN / "metadata_primary.parquet").reset_index(drop=True)
    for col in ("sample_id", "locus_id", "gene_id", "chromosome", "TSS", "cell_type", "split"):
        assert meta3[col].astype(str).tolist() == meta4[col].astype(str).tolist(), col

    e3 = np.load(E3A_HUMAN / "embeddings_primary.npz", allow_pickle=True)
    e4 = np.load(E4A_HUMAN / "embeddings_primary.npz", allow_pickle=True)
    assert len(meta3) == e3["target"].shape[0] == e4["central_patch"].shape[0]
    assert (e4["embedding_status"].astype(str) == "encoded").all()

    mask = meta3["gene_id"].astype(str).isin(unique_set).to_numpy()
    # Keep original E3A row index for joining caches
    cohort = meta3.loc[mask].copy()
    cohort["e3a_row_index"] = np.flatnonzero(mask).astype(np.int64)
    # Attach ChromBERT mapping fields
    map_u = mapping.loc[mapping["mapping_status"] == "unique"].copy()
    map_u["gene_id"] = map_u["gene_id"].astype(str)
    cohort = cohort.merge(
        map_u[
            [
                "gene_id",
                "build_region_index",
                "chrombert_start",
                "chrombert_end",
                "mapping_status",
            ]
        ],
        on="gene_id",
        how="left",
        validate="m:1",
    )
    assert cohort["build_region_index"].notna().all()
    assert (cohort["mapping_status"] == "unique").all()

    # Verify split consistency with chromosome rule
    derived = cohort["chromosome"].astype(str).map(assign_split)
    assert (derived.to_numpy() == cohort["split"].astype(str).to_numpy()).all()

    # Unique-gene table (one row per gene; ChromBERT cache index order)
    genes = (
        cohort.drop_duplicates("gene_id")
        .sort_values(["chromosome", "TSS", "gene_id"])
        .loc[
            :,
            [
                "gene_id",
                "chromosome",
                "TSS",
                "split",
                "build_region_index",
                "chrombert_start",
                "chrombert_end",
                "locus_id",
            ],
        ]
        .reset_index(drop=True)
    )
    genes["cb_gene_index"] = np.arange(len(genes), dtype=np.int64)
    # Map gene -> cb_gene_index onto cohort rows
    g2i = dict(zip(genes["gene_id"].astype(str), genes["cb_gene_index"].astype(int)))
    cohort["cb_gene_index"] = cohort["gene_id"].astype(str).map(g2i).astype(np.int64)

    # Split indices into cohort-local coordinates (0..N_common-1)
    cohort = cohort.reset_index(drop=True)
    cohort["cohort_row_index"] = np.arange(len(cohort), dtype=np.int64)
    splits = {
        "train": cohort.index[cohort["split"] == "train"].to_numpy(dtype=np.int64),
        "validation": cohort.index[cohort["split"] == "validation"].to_numpy(dtype=np.int64),
        "test": cohort.index[cohort["split"] == "test"].to_numpy(dtype=np.int64),
    }
    assert set(cohort.loc[splits["validation"], "chromosome"]) == {VAL_CHROM}
    assert set(cohort.loc[splits["test"], "chromosome"]) == set(TEST_CHROMS)

    # Cell-type balance
    cell_split = (
        cohort.groupby(["split", "cell_type"]).size().unstack(fill_value=0).to_dict()
    )
    split_counts = {k: int(len(v)) for k, v in splits.items()}
    cell_counts = cohort["cell_type"].value_counts().to_dict()

    # Genes dropped from full E3A
    full_genes = set(meta3["gene_id"].astype(str).unique())
    dropped = sorted(full_genes - unique_set)

    # Persist
    cohort_path = COHORT_DIR / "e3a_cb_common_rows.parquet"
    genes_path = COHORT_DIR / "e3a_cb_common_genes.parquet"
    splits_path = COHORT_DIR / "e3a_cb_common_split_indices.npz"
    cohort.to_parquet(cohort_path, index=False)
    genes.to_parquet(genes_path, index=False)
    np.savez_compressed(
        splits_path,
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
        e3a_row_index=cohort["e3a_row_index"].to_numpy(dtype=np.int64),
        cb_gene_index=cohort["cb_gene_index"].to_numpy(dtype=np.int64),
    )

    # Feature slices aligned to cohort order (for convenience; optional)
    y = np.asarray(e3["target"], dtype=np.float64)[mask]
    Xh = np.asarray(e4["central_patch"], dtype=np.float32)[mask]
    Xe = np.asarray(e3["E_S"], dtype=np.float32)[mask]
    feat_path = COHORT_DIR / "e3a_cb_common_features.npz"
    np.savez_compressed(
        feat_path,
        target=y,
        central_patch=Xh,
        E_S=Xe,
        e3a_row_index=cohort["e3a_row_index"].to_numpy(dtype=np.int64),
        cb_gene_index=cohort["cb_gene_index"].to_numpy(dtype=np.int64),
        sample_id=cohort["sample_id"].astype(str).to_numpy(),
        gene_id=cohort["gene_id"].astype(str).to_numpy(),
        cell_type=cohort["cell_type"].astype(str).to_numpy(),
        chromosome=cohort["chromosome"].astype(str).to_numpy(),
        split=cohort["split"].astype(str).to_numpy(),
    )

    summary = {
        "cohort_id": "E3A-CB-COMMON",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mapping": str(MAPPING),
        "source_e3a_meta": str(E3A_HUMAN / "metadata_primary.parquet"),
        "filter": "mapping_status=unique only; no nearest-bin fallback",
        "n_full_e3a_rows": int(len(meta3)),
        "n_full_e3a_unique_genes": int(meta3["gene_id"].nunique()),
        "n_cb_unique_genes": int(len(genes)),
        "n_genes_dropped_missing_chrombert": int(len(dropped)),
        "n_cohort_rows": int(len(cohort)),
        "n_cell_types": int(cohort["cell_type"].nunique()),
        "cell_counts": {str(k): int(v) for k, v in cell_counts.items()},
        "split_counts": split_counts,
        "rows_per_split_per_cell": {
            split: {
                str(cell): int(n)
                for cell, n in cohort.loc[cohort["split"] == split, "cell_type"].value_counts().items()
            }
            for split in ("train", "validation", "test")
        },
        "validation_chromosomes": [VAL_CHROM],
        "test_chromosomes": sorted(TEST_CHROMS),
        "paths": {
            "rows": str(cohort_path),
            "genes": str(genes_path),
            "splits": str(splits_path),
            "features": str(feat_path),
        },
        "full_e9_reference_note": (
            "Original full-E3A E9 A_e5b_concat test Pearson 0.7445±0.0028 / MSE 2.0720±0.0225 "
            "on n_test=9420 remains the historical full-cohort reference; Phase-2 compares on "
            "E3A-CB-COMMON only."
        ),
        "qc": {
            "three_cells_per_gene": bool(
                (cohort.groupby("gene_id")["cell_type"].nunique() == 3).all()
            ),
            "n_rows_equals_3_times_genes": bool(len(cohort) == 3 * len(genes)),
            "finite_targets": bool(np.isfinite(y).all()),
            "finite_hicf": bool(np.isfinite(Xh).all()),
            "finite_mix_es": bool(np.isfinite(Xe).all()),
        },
    }

    out = COHORT_DIR / "E3A_CB_COMMON_SUMMARY.json"
    out.write_text(json.dumps(summary, indent=2))
    (DIAG / "e3a_cb_common_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
