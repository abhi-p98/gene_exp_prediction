"""HiCFoundation unique-locus extraction manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ge_hic_pred.constants import REPO_ROOT, RESOLUTION_BP, repo_path
from ge_hic_pred.hicfoundation.sparse_cache import WINDOW_SIZES, compute_window_bounds
from ge_hic_pred.splits import assign_split


def _chrom_n_bins_lookup() -> dict[str, int]:
    import hicstraw

    hic_path = repo_path("datasets_source/human/dmso/hic/4DNFIKMJRM5C.hic")
    hic = hicstraw.HiCFile(str(hic_path))
    out: dict[str, int] = {}
    for c in hic.getChromosomes():
        name = c.name
        if name.isdigit():
            chrom = f"chr{name}"
            out[chrom] = int((c.length + RESOLUTION_BP - 1) // RESOLUTION_BP)
    return out


def build_hicfoundation_manifest(
    gene_index_path: Path | None = None,
    unique_only: bool = True,
) -> pd.DataFrame:
    """
    One row per autosomal 5-kb TSS locus in the static gene universe.

  When ``unique_only=True`` (legacy manifest), only bins with at least one
  gene where ``is_unique_5kb`` are retained (36,779 loci). When
  ``unique_only=False``, every bin referenced by any expressed gene is
  retained (42,645 loci, matching ARCH3D structural universe).

    Genes sharing a bin reuse the same locus_id.
    """
    gi_path = gene_index_path or repo_path("indices/human/gene_index.parquet")
    gi = pd.read_parquet(gi_path)

    static = gi.drop_duplicates("gene_id")[
        ["gene_id", "gene_name", "chr", "tss", "bin5", "is_unique_5kb", "n_genes_in_bin5"]
    ]
    static = static[static["chr"].str.match(r"^chr([1-9]|1[0-9]|2[0-2])$")]
    if unique_only:
        static = static[static["is_unique_5kb"]]

    static["split"] = static["chr"].map(assign_split)
    static = static[static["split"] != "excluded_non_autosome"]

    locus = (
        static.groupby(["chr", "bin5"], as_index=False)
        .agg(
            tss=("tss", "min"),
            n_genes=("gene_id", "count"),
            n_genes_in_bin5=("n_genes_in_bin5", "max"),
            gene_ids=("gene_id", lambda x: ",".join(sorted(x))),
            gene_names=("gene_name", lambda x: ",".join(sorted(set(x)))),
            split=("split", "first"),
        )
        .sort_values(["chr", "bin5"])
        .reset_index(drop=True)
    )
    locus["is_unique_5kb"] = locus["n_genes"] == 1
    locus["locus_id"] = [f"{r.chr}:{r.bin5}" for r in locus.itertuples()]
    locus["resolution_bp"] = RESOLUTION_BP
    locus["splits"] = locus["split"]  # backward compat with pilot tooling

    n_bins = _chrom_n_bins_lookup()
    for w in WINDOW_SIZES:
        bounds_json = []
        padding_flags = []
        for r in locus.itertuples():
            nb = n_bins.get(r.chr, 0)
            b = compute_window_bounds(r.chr, int(r.bin5), w, nb)
            bounds_json.append(json.dumps(b.to_dict()))
            padding_flags.append(b.padding_occurred)
        locus[f"window_{w}"] = bounds_json
        locus[f"padding_{w}"] = padding_flags

    return locus


def manifest_summary(manifest: pd.DataFrame) -> dict[str, Any]:
    split_col = "split" if "split" in manifest.columns else "splits"
    by_split = (
        manifest[split_col].str.split(",").explode().value_counts().to_dict()
        if split_col == "splits"
        else manifest[split_col].value_counts().to_dict()
    )
    summary: dict[str, Any] = {
        "n_loci": len(manifest),
        "n_genes_represented": int(manifest["n_genes"].sum()),
        "n_unique_5kb_loci": int(manifest["is_unique_5kb"].sum()) if "is_unique_5kb" in manifest.columns else None,
        "n_collision_loci": int((~manifest["is_unique_5kb"]).sum()) if "is_unique_5kb" in manifest.columns else None,
        "by_split": by_split,
        "by_chromosome": manifest.groupby("chr").size().to_dict(),
        "padding_counts": {
            str(w): int(manifest[f"padding_{w}"].sum()) for w in WINDOW_SIZES
        },
        "window_sizes": list(WINDOW_SIZES),
        "grid_tokens": {str(w): w // 16 for w in WINDOW_SIZES},
    }
    return summary


def save_manifest(
    out_path: Path | None = None,
    summary_path: Path | None = None,
    unique_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out_path = out_path or REPO_ROOT / "indices/human/hicfoundation_locus_manifest.parquet"
    summary_path = summary_path or REPO_ROOT / "indices/human/hicfoundation_locus_manifest_summary.json"

    manifest = build_hicfoundation_manifest(unique_only=unique_only)
    summary = manifest_summary(manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return manifest, summary


def validate_full_manifest(
    full_manifest: pd.DataFrame,
    unique_manifest: pd.DataFrame | None = None,
    arch3d_n_loci: int = 42645,
) -> dict[str, Any]:
    """Validate proposed full manifest against ARCH3D universe and legacy unique subset."""
    if unique_manifest is None:
        unique_manifest = build_hicfoundation_manifest(unique_only=True)
    full_ids = set(full_manifest["locus_id"])
    unique_ids = set(unique_manifest["locus_id"])
    missing_from_unique = full_ids - unique_ids
    extra_vs_unique = unique_ids - full_ids
    collision_only_added = full_ids - unique_ids

    checks = {
        "n_loci": len(full_manifest),
        "expected_n_loci": arch3d_n_loci,
        "count_match": len(full_manifest) == arch3d_n_loci,
        "unique_subset_contained": unique_ids <= full_ids,
        "n_unique_loci_in_full": int(full_manifest["is_unique_5kb"].sum()),
        "n_collision_loci_in_full": int((~full_manifest["is_unique_5kb"]).sum()),
        "n_added_vs_unique_manifest": len(missing_from_unique),
        "n_missing_vs_unique_manifest": len(extra_vs_unique),
        "expected_added_vs_unique": 5866,
        "added_count_match": len(missing_from_unique) == 5866,
        "duplicate_locus_ids": int(full_manifest["locus_id"].duplicated().sum()),
        "required_columns_present": all(
            c in full_manifest.columns
            for c in (
                "locus_id", "chr", "bin5", "tss", "gene_ids", "n_genes",
                "n_genes_in_bin5", "is_unique_5kb", "split",
            )
        ),
    }
    checks["passed"] = (
        checks["count_match"]
        and checks["unique_subset_contained"]
        and checks["duplicate_locus_ids"] == 0
        and checks["required_columns_present"]
        and len(extra_vs_unique) == 0
    )
    return checks
