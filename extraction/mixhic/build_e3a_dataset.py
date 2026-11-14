#!/usr/bin/env python3
"""Phase E3A: join E2 embeddings to E1 targets and define chromosome splits.

No model training. Designed for SLURM (CPU is sufficient; GPU optional/unused).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from extraction.bootstrap import ensure_sys_path
from extraction.config import mixhic_paths, work_dir
ensure_sys_path()
_MIX = mixhic_paths()
REPO = work_dir()
E1_ROOT = REPO / "mixhic" / "E1_targets"
E2_ROOT = Path(_MIX["e2_out"])
OUT_ROOT = Path(_MIX["e3a_out"])

HUMAN_CELLS = ("GM12878", "K562", "IMR90")
MOUSE_CELLS = ("ES_E14", "CH12LX")

VAL_CHROMS = frozenset({"chr4"})
TEST_CHROMS = frozenset({"chr5", "chr11", "chr14"})
EXCLUDED_CHROMS = frozenset({"chrX", "chrY", "chrM", "chrMT"})

JOIN_KEYS = ("gene_id", "locus_id", "chromosome", "TSS")


def assign_split(chrom: str) -> str:
    if chrom in EXCLUDED_CHROMS:
        return "excluded"
    if chrom in VAL_CHROMS:
        return "validation"
    if chrom in TEST_CHROMS:
        return "test"
    # remaining autosomes
    if chrom.startswith("chr") and chrom[3:].isdigit():
        return "train"
    return "excluded"


def load_e2(cell: str, species: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    meta = pd.read_parquet(E2_ROOT / species / f"{cell}_meta.parquet")
    z = np.load(E2_ROOT / species / f"{cell}_embeddings.npz", allow_pickle=True)
    # Prefer meta table; cross-check against npz metadata arrays.
    assert len(meta) == len(z["E_I"]) == len(z["E_S"]) == len(z["E_IS"])
    assert list(meta["gene_id"].astype(str)) == list(z["gene_id"].astype(str))
    assert list(meta["locus_id"].astype(str)) == list(z["locus_id"].astype(str))
    assert list(meta["chromosome"].astype(str)) == list(z["chromosome"].astype(str))
    assert np.array_equal(meta["TSS"].to_numpy(), z["TSS"])
    assert list(meta["E0_row_index"].to_numpy()) == list(range(len(meta)))
    emb = {
        "E_I": np.asarray(z["E_I"], dtype=np.float32),
        "E_S": np.asarray(z["E_S"], dtype=np.float32),
        "E_IS": np.asarray(z["E_IS"], dtype=np.float32),
    }
    meta = meta.copy()
    meta["gene_id"] = meta["gene_id"].astype(str)
    meta["locus_id"] = meta["locus_id"].astype(str)
    meta["chromosome"] = meta["chromosome"].astype(str)
    meta["cell_type"] = meta["cell_type"].astype(str)
    return meta, emb


def load_e1(cell: str, species: str) -> pd.DataFrame:
    t = pd.read_parquet(E1_ROOT / species / f"{cell}_targets.parquet")
    t = t.copy()
    t["gene_id"] = t["gene_id"].astype(str)
    t["locus_id"] = t["locus_id"].astype(str)
    t["chromosome"] = t["chromosome"].astype(str)
    t["cell_type"] = t["cell_type"].astype(str)
    assert set(t["cell_type"].unique()) == {cell}
    return t


def resolve_mouse_e2_duplicates(
    meta: pd.DataFrame, emb: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Handle Vmn1r216 exact duplicate E0 rows preserved in E2."""
    meta = meta.reset_index(drop=True)
    key = meta["gene_id"].astype(str) + "|" + meta["locus_id"].astype(str)
    report: dict[str, Any] = {"n_duplicate_key_rows": int(key.duplicated(keep=False).sum()), "actions": []}

    keep_positions: list[int] = []
    for k, group in meta.groupby(key, sort=False):
        idxs = group.index.to_numpy().tolist()
        if len(idxs) == 1:
            keep_positions.append(int(idxs[0]))
            continue
        rows = meta.loc[idxs]
        if rows["chromosome"].nunique() != 1 or rows["TSS"].nunique() != 1:
            raise RuntimeError(f"HARD-STOP: duplicate key {k} has conflicting chrom/TSS")
        i0 = int(idxs[0])
        for name in ("E_I", "E_S", "E_IS"):
            for j in idxs[1:]:
                if not np.array_equal(emb[name][i0], emb[name][int(j)]):
                    raise RuntimeError(
                        f"HARD-STOP: duplicate E2 rows for {k} have NON-identical embeddings; investigate"
                    )
        ordered = sorted(idxs, key=lambda i: int(meta.loc[i, "E0_row_index"]))
        keep = int(ordered[0])
        dropped = [int(i) for i in ordered[1:]]
        keep_positions.append(keep)
        report["actions"].append(
            {
                "gene_locus_key": str(k),
                "kept_E0_row_index": int(meta.loc[keep, "E0_row_index"]),
                "dropped_E0_row_index": [int(meta.loc[i, "E0_row_index"]) for i in dropped],
                "embeddings_identical": True,
                "rule": "keep_lowest_E0_row_index",
            }
        )

    keep_positions = sorted(keep_positions)
    meta2 = meta.iloc[keep_positions].reset_index(drop=True)
    emb2 = {k: v[keep_positions] for k, v in emb.items()}
    report["n_rows_before"] = int(len(meta))
    report["n_rows_after"] = int(len(meta2))
    report["n_rows_dropped"] = int(len(meta) - len(meta2))
    return meta2, emb2, report


def join_cell(cell: str, species: str) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    e1 = load_e1(cell, species)
    e2_meta, e2_emb = load_e2(cell, species)
    audit: dict[str, Any] = {
        "cell": cell,
        "species": species,
        "n_e1": int(len(e1)),
        "n_e2_raw": int(len(e2_meta)),
    }

    if species == "mouse":
        e2_meta, e2_emb, dup_rep = resolve_mouse_e2_duplicates(e2_meta, e2_emb)
        audit["duplicate_resolution"] = dup_rep
        # Rmrp: present in E2, absent in E1
        e2_only = set(zip(e2_meta["gene_id"], e2_meta["locus_id"])) - set(
            zip(e1["gene_id"], e1["locus_id"])
        )
        audit["e2_only_gene_locus"] = sorted([f"{g}|{l}" for g, l in e2_only])
        audit["excluded_no_e1_target"] = audit["e2_only_gene_locus"]
    else:
        audit["duplicate_resolution"] = {"n_duplicate_key_rows": 0, "actions": []}
        audit["excluded_no_e1_target"] = []

    # Attach embeddings to E2 meta via positional index (after dedup), then join on keys.
    e2 = e2_meta.copy()
    e2["_e2_pos"] = np.arange(len(e2), dtype=np.int64)

    # Verify key uniqueness on both sides before join
    e1_key = e1[list(JOIN_KEYS)].astype(str).agg("|".join, axis=1)
    e2_key = e2[list(JOIN_KEYS)].astype(str).agg("|".join, axis=1)
    if e1_key.duplicated().any():
        raise RuntimeError(f"{cell}: duplicate JOIN_KEYS in E1")
    if e2_key.duplicated().any():
        raise RuntimeError(f"{cell}: duplicate JOIN_KEYS in E2 after dedup")

    merged = e1.merge(
        e2[["E0_row_index", "_e2_pos"] + list(JOIN_KEYS) + ["cell_type"]],
        on=list(JOIN_KEYS) + ["cell_type"],
        how="inner",
        validate="one_to_one",
    )
    unmatched_e1 = e1.merge(
        e2[list(JOIN_KEYS) + ["cell_type"]],
        on=list(JOIN_KEYS) + ["cell_type"],
        how="left",
        indicator=True,
    )
    unmatched_e1 = unmatched_e1[unmatched_e1["_merge"] == "left_only"]
    if len(unmatched_e1):
        raise RuntimeError(
            f"{cell}: {len(unmatched_e1)} E1 rows failed to join to E2; "
            f"examples={unmatched_e1[list(JOIN_KEYS)].head(5).to_dict('records')}"
        )

    # Expected count reconciliation
    if species == "human":
        expected = 20609
    else:
        expected = 24410  # E1 validated count
    if len(merged) != expected:
        raise RuntimeError(
            f"{cell}: joined n={len(merged)} != expected {expected} "
            f"(E1={len(e1)}, E2_after_dedup={len(e2)})"
        )
    if species == "mouse" and len(merged) != len(e1):
        raise RuntimeError(f"{cell}: mouse joined count != E1 count")

    # Pull embeddings in joined order via _e2_pos (NOT by assuming E1 row order)
    pos = merged["_e2_pos"].to_numpy()
    emb = {k: e2_emb[k][pos] for k in ("E_I", "E_S", "E_IS")}

    # Post-join alignment checks
    for col in JOIN_KEYS:
        # values already from merge equality
        pass
    assert len(emb["E_I"]) == len(merged)
    assert np.isfinite(emb["E_I"]).all() and np.isfinite(emb["E_S"]).all() and np.isfinite(emb["E_IS"]).all()
    assert np.isfinite(merged["log2_TPM_plus_1"].to_numpy()).all()
    assert not merged.duplicated(subset=["cell_type", "gene_id", "locus_id"]).any()

    # Spot-check: reconstruct join key consistency with E2 source row
    for i in [0, len(merged) // 2, len(merged) - 1]:
        p = int(merged.iloc[i]["_e2_pos"])
        for col in JOIN_KEYS:
            if str(merged.iloc[i][col]) != str(e2.iloc[p][col]):
                raise RuntimeError(f"{cell}: post-join key mismatch at row {i} col {col}")

    merged = merged.drop(columns=["_e2_pos"]).reset_index(drop=True)
    merged["sample_id"] = (
        merged["cell_type"].astype(str)
        + "|"
        + merged["gene_id"].astype(str)
        + "|"
        + merged["locus_id"].astype(str)
    )
    merged["split"] = merged["chromosome"].map(assign_split)

    audit["n_joined"] = int(len(merged))
    audit["n_excluded_chrom"] = int((merged["split"] == "excluded").sum())
    audit["n_primary"] = int((merged["split"] != "excluded").sum())
    audit["split_counts"] = merged["split"].value_counts().to_dict()
    audit["status"] = "PASS"
    return merged, emb, audit


def target_stats(y: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    return {
        "n": int(len(y)),
        "min": float(y.min()) if len(y) else None,
        "max": float(y.max()) if len(y) else None,
        "mean": float(y.mean()) if len(y) else None,
        "median": float(np.median(y)) if len(y) else None,
        "p90": float(np.percentile(y, 90)) if len(y) else None,
        "n_zero_equiv": int((y == 0).sum()) if len(y) else 0,
        "n_nan": int(np.isnan(y).sum()),
        "n_inf": int(np.isinf(y).sum()),
    }


def leakage_audit(meta: pd.DataFrame) -> dict[str, Any]:
    """meta must include sample_id, gene_id, locus_id, chromosome, cell_type, split."""
    primary = meta[meta["split"] != "excluded"].copy()
    issues: list[str] = []

    # no duplicate (cell_type, locus)
    if primary.duplicated(subset=["cell_type", "locus_id", "gene_id"]).any():
        issues.append("duplicate (cell_type, gene_id, locus_id) in primary")

    # no locus in >1 split (locus_id alone can collide across chroms theoretically;
    # use gene_id|locus_id which is stable across cell types)
    locus_key = primary["gene_id"] + "|" + primary["locus_id"]
    split_per_locus = primary.groupby(locus_key)["split"].nunique()
    if (split_per_locus > 1).any():
        issues.append("locus appears in more than one split")

    # chromosome must map to exactly one split
    chrom_splits = primary.groupby("chromosome")["split"].nunique()
    if (chrom_splits > 1).any():
        issues.append("chromosome maps to conflicting splits")

    # same gene across cells stays in same partition
    gene_splits = primary.groupby("gene_id")["split"].nunique()
    if (gene_splits > 1).any():
        issues.append("gene_id spans multiple splits")

    # split chromosome sets disjoint
    sets = {
        s: set(primary.loc[primary["split"] == s, "chromosome"].unique())
        for s in ("train", "validation", "test")
    }
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        issues.append("chromosome sets overlap across splits")

    # validate expected chrom membership
    if sets["validation"] != VAL_CHROMS & set(primary["chromosome"].unique()):
        # allow empty if no chr4 (shouldn't happen)
        if not sets["validation"].issubset(VAL_CHROMS):
            issues.append(f"validation chroms unexpected: {sets['validation']}")
    if not sets["test"].issubset(TEST_CHROMS):
        issues.append(f"test chroms unexpected: {sets['test']}")
    if sets["train"] & (VAL_CHROMS | TEST_CHROMS | EXCLUDED_CHROMS):
        issues.append("train contains val/test/excluded chroms")

    # excluded chroms not in primary
    if set(primary["chromosome"]) & EXCLUDED_CHROMS:
        issues.append("excluded chroms present in primary")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "chrom_sets": {k: sorted(v) for k, v in sets.items()},
        "n_primary": int(len(primary)),
        "n_unique_locus_keys": int(locus_key.nunique()),
        "n_unique_sample_id": int(primary["sample_id"].nunique()),
    }


def counts_table(meta: pd.DataFrame) -> pd.DataFrame:
    primary = meta[meta["split"] != "excluded"]
    g = (
        primary.groupby(["split", "cell_type", "chromosome"], observed=True)
        .size()
        .reset_index(name="n")
        .sort_values(["split", "cell_type", "chromosome"])
    )
    return g


def save_species_bundle(
    species: str,
    meta: pd.DataFrame,
    emb: dict[str, np.ndarray],
    cell_audits: list[dict],
    is_primary_human: bool,
) -> dict[str, Any]:
    out = OUT_ROOT / species
    out.mkdir(parents=True, exist_ok=True)

    # Ensure embedding row order matches meta
    assert len(meta) == len(emb["E_I"]) == len(emb["E_S"]) == len(emb["E_IS"])
    assert np.isfinite(emb["E_I"]).all() and np.isfinite(emb["E_S"]).all() and np.isfinite(emb["E_IS"]).all()
    y = meta["log2_TPM_plus_1"].to_numpy(dtype=np.float32)
    assert np.isfinite(y).all()

    # Global sample index aligned to embedding rows
    meta = meta.reset_index(drop=True)
    meta["row_index"] = np.arange(len(meta), dtype=np.int64)

    leak = leakage_audit(meta)
    if not leak["ok"]:
        raise RuntimeError(f"Leakage audit FAIL ({species}): {leak['issues']}")

    prim_pos = np.where(meta["split"].to_numpy() != "excluded")[0]
    meta_primary = meta.iloc[prim_pos].reset_index(drop=True)
    meta_primary["primary_row_index"] = np.arange(len(meta_primary), dtype=np.int64)

    emb_primary = {k: v[prim_pos] for k, v in emb.items()}
    y_primary = y[prim_pos]

    assert len(emb_primary["E_I"]) == len(meta_primary) == len(y_primary)

    split_indices = {
        "train": meta_primary.index[meta_primary["split"] == "train"].to_numpy(dtype=np.int64),
        "validation": meta_primary.index[meta_primary["split"] == "validation"].to_numpy(dtype=np.int64),
        "test": meta_primary.index[meta_primary["split"] == "test"].to_numpy(dtype=np.int64),
    }

    # Save
    meta_path = out / "metadata.parquet"
    meta_primary_path = out / "metadata_primary.parquet"
    meta.to_parquet(meta_path, index=False)
    meta_primary.to_parquet(meta_primary_path, index=False)

    np.savez_compressed(
        out / "embeddings_primary.npz",
        E_I=emb_primary["E_I"],
        E_S=emb_primary["E_S"],
        E_IS=emb_primary["E_IS"],
        target=y_primary,
        primary_row_index=meta_primary["primary_row_index"].to_numpy(),
        sample_id=meta_primary["sample_id"].astype(str).to_numpy(),
    )
    np.savez_compressed(
        out / "embeddings_full_joined.npz",
        E_I=emb["E_I"],
        E_S=emb["E_S"],
        E_IS=emb["E_IS"],
        target=y,
        row_index=meta["row_index"].to_numpy(),
        sample_id=meta["sample_id"].astype(str).to_numpy(),
    )
    np.savez_compressed(
        out / "split_indices.npz",
        train=split_indices["train"],
        validation=split_indices["validation"],
        test=split_indices["test"],
    )

    counts = counts_table(meta)
    counts.to_csv(out / "counts_split_cell_chrom.tsv", sep="\t", index=False)

    y_by_split = {
        s: target_stats(y_primary[split_indices[s]]) for s in ("train", "validation", "test")
    }

    excluded_meta = meta[meta["split"] == "excluded"]
    summary = {
        "species": species,
        "is_primary_human_benchmark": is_primary_human,
        "n_joined_full": int(len(meta)),
        "n_primary": int(len(meta_primary)),
        "n_excluded_chrom_rows": int(len(excluded_meta)),
        "excluded_chromosomes": sorted(excluded_meta["chromosome"].unique().tolist()),
        "split_counts_primary": {
            s: int(len(split_indices[s])) for s in ("train", "validation", "test")
        },
        "embedding_dims": {
            "E_I": list(emb_primary["E_I"].shape),
            "E_S": list(emb_primary["E_S"].shape),
            "E_IS": list(emb_primary["E_IS"].shape),
        },
        "target_stats_by_split": y_by_split,
        "leakage_audit": leak,
        "cell_audits": cell_audits,
        "split_definition": {
            "validation": sorted(VAL_CHROMS),
            "test": sorted(TEST_CHROMS),
            "train": "remaining autosomes",
            "excluded": sorted(EXCLUDED_CHROMS),
        },
        "no_embedding_transform_applied": True,
        "cell_type_as_input_feature": False,
        "outputs": {
            "metadata_full": str(meta_path),
            "metadata_primary": str(meta_primary_path),
            "embeddings_primary": str(out / "embeddings_primary.npz"),
            "embeddings_full_joined": str(out / "embeddings_full_joined.npz"),
            "split_indices": str(out / "split_indices.npz"),
            "counts_tsv": str(out / "counts_split_cell_chrom.tsv"),
        },
        "status": "PASS",
    }
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_report(human: dict, mouse: dict) -> None:
    lines: list[str] = []
    lines.append("# E3A Dataset Report — Leakage-free MIX-HIC Embedding → Expression Dataset")
    lines.append("")
    lines.append(f"**Experiment root:** `experiments/mixhic_epigenomic_prediction/E3A_dataset/`")
    lines.append(f"**Date:** {time.strftime('%Y-%m-%d')}")
    lines.append("**Hard stop:** no prediction models trained.")
    lines.append("")
    lines.append("## 1. Inputs confirmed")
    lines.append("")
    lines.append("- E1 targets: validated TPM → `log2(mean_TPM+1)` under `E1_targets/`")
    lines.append("- E2 embeddings: frozen MIX-HIC E-I/E-S/E-IS under `E2_embeddings/`")
    lines.append("- Join keys: `gene_id`, `locus_id`, `chromosome`, `TSS`, `cell_type` (never row order alone)")
    lines.append("")
    lines.append("## 2. Join / exclusion summary")
    lines.append("")
    lines.append("### Human")
    lines.append("")
    for a in human["cell_audits"]:
        lines.append(
            f"- **{a['cell']}**: E1={a['n_e1']}, E2={a['n_e2_raw']}, joined={a['n_joined']} → **{a['status']}**"
        )
    lines.append("")
    lines.append("### Mouse caveats")
    lines.append("")
    for a in mouse["cell_audits"]:
        dup = a.get("duplicate_resolution", {})
        lines.append(
            f"- **{a['cell']}**: E1={a['n_e1']}, E2_raw={a['n_e2_raw']}, "
            f"after_dedup={dup.get('n_rows_after')}, joined={a['n_joined']}, "
            f"excluded_no_target={a.get('excluded_no_e1_target')} → **{a['status']}**"
        )
        for act in dup.get("actions", []):
            lines.append(
                f"  - Duplicate `{act['gene_locus_key']}`: embeddings identical; "
                f"kept E0_row_index={act['kept_E0_row_index']}, dropped={act['dropped_E0_row_index']}"
            )
    lines.append("")
    lines.append("`Rmrp` excluded from supervised sets (E2 embedding present, no E1 target).")
    lines.append("Mouse supervised joined count reconciles to E1 validated count (24,410/cell) before chrom filtering.")
    lines.append("")
    lines.append("## 3. Chromosome split (primary human)")
    lines.append("")
    lines.append("| Split | Chromosomes |")
    lines.append("|-------|-------------|")
    lines.append("| validation | chr4 |")
    lines.append("| test | chr5, chr11, chr14 |")
    lines.append("| train | remaining autosomes |")
    lines.append("| excluded from primary | chrX (and chrY/chrM if present) |")
    lines.append("")
    lines.append("Matches project-wide protocol (`configs/full_training_experiment.yaml` / MIX-M2E).")
    lines.append("Split assigned by genomic chromosome; all cell types share the same locus→split map.")
    lines.append("")
    lines.append("## 4. Primary human counts")
    lines.append("")
    lines.append(f"- Joined full (incl. excluded chroms): **{human['n_joined_full']}**")
    lines.append(f"- Primary benchmark: **{human['n_primary']}**")
    lines.append(f"- Excluded chrom rows: **{human['n_excluded_chrom_rows']}** ({human['excluded_chromosomes']})")
    lines.append(f"- Train / val / test: **{human['split_counts_primary']}**")
    lines.append(f"- Embedding shapes: `{human['embedding_dims']}`")
    lines.append("")
    lines.append("### Target stats by split (`log2(mean_TPM+1)`)")
    lines.append("")
    lines.append("| Split | N | median | mean | min | max | n_zero |")
    lines.append("|-------|---|--------|------|-----|-----|--------|")
    for s, st in human["target_stats_by_split"].items():
        lines.append(
            f"| {s} | {st['n']} | {st['median']:.4f} | {st['mean']:.4f} | {st['min']:.4f} | {st['max']:.4f} | {st['n_zero_equiv']} |"
        )
    lines.append("")
    lines.append("Detailed `split × cell_type × chromosome` counts: `human/counts_split_cell_chrom.tsv`.")
    lines.append("")
    lines.append("## 5. Leakage audit (human primary)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(human["leakage_audit"], indent=2))
    lines.append("```")
    lines.append("")
    lines.append("Also verified:")
    lines.append("- no train-derived embedding preprocessing applied")
    lines.append("- E-I / E-S / E-IS share identical row order with metadata/target")
    lines.append("- zero NaN/Inf in embeddings and targets")
    lines.append("- cell_type kept as metadata only (not an input feature)")
    lines.append("")
    lines.append("## 6. Mouse (separate; not in primary human benchmark)")
    lines.append("")
    lines.append(f"- Joined full: **{mouse['n_joined_full']}**; primary (autosome splits): **{mouse['n_primary']}**")
    lines.append(f"- Train / val / test: **{mouse['split_counts_primary']}**")
    lines.append(f"- Leakage audit ok: **{mouse['leakage_audit']['ok']}**")
    lines.append("- Human and mouse never mixed.")
    lines.append("")
    lines.append("## 7. Outputs")
    lines.append("")
    lines.append("```")
    lines.append("E3A_dataset/")
    lines.append("  human/  metadata_primary.parquet, embeddings_primary.npz, split_indices.npz, ...")
    lines.append("  mouse/  (same layout)")
    lines.append("  E3A_build_summary.json")
    lines.append("  E3A_DATASET_REPORT.md")
    lines.append("```")
    lines.append("")
    lines.append("## 8. Final status")
    lines.append("")
    ok = human["status"] == "PASS" and mouse["status"] == "PASS"
    lines.append(f"**Overall: {'PASS' if ok else 'FAIL'}**")
    lines.append("")
    lines.append("Next phase (not started): train predictors on E3A human primary splits.")
    (OUT_ROOT / "E3A_DATASET_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="all", choices=["all", "human", "mouse"])
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    human_summary = None
    mouse_summary = None

    if args.species in ("all", "human"):
        metas = []
        emb_parts = {"E_I": [], "E_S": [], "E_IS": []}
        audits = []
        for cell in HUMAN_CELLS:
            m, e, a = join_cell(cell, "human")
            metas.append(m)
            for k in emb_parts:
                emb_parts[k].append(e[k])
            audits.append(a)
            print(f"[human/{cell}] joined={a['n_joined']} splits={a['split_counts']}", flush=True)
        meta = pd.concat(metas, ignore_index=True)
        emb = {k: np.concatenate(v, axis=0) for k, v in emb_parts.items()}
        # pooled sample uniqueness
        assert meta["sample_id"].is_unique
        human_summary = save_species_bundle("human", meta, emb, audits, is_primary_human=True)
        print("[human] PASS", human_summary["split_counts_primary"], flush=True)

    if args.species in ("all", "mouse"):
        metas = []
        emb_parts = {"E_I": [], "E_S": [], "E_IS": []}
        audits = []
        for cell in MOUSE_CELLS:
            m, e, a = join_cell(cell, "mouse")
            metas.append(m)
            for k in emb_parts:
                emb_parts[k].append(e[k])
            audits.append(a)
            print(
                f"[mouse/{cell}] joined={a['n_joined']} excluded_no_target={a['excluded_no_e1_target']}",
                flush=True,
            )
        meta = pd.concat(metas, ignore_index=True)
        emb = {k: np.concatenate(v, axis=0) for k, v in emb_parts.items()}
        assert meta["sample_id"].is_unique
        mouse_summary = save_species_bundle("mouse", meta, emb, audits, is_primary_human=False)
        print("[mouse] PASS", mouse_summary["split_counts_primary"], flush=True)

    if args.species == "all":
        assert human_summary is not None and mouse_summary is not None
        write_report(human_summary, mouse_summary)
        overall = {
            "phase": "E3A_dataset",
            "elapsed_sec": time.time() - t0,
            "human": human_summary,
            "mouse": mouse_summary,
            "overall_pass": human_summary["status"] == "PASS" and mouse_summary["status"] == "PASS",
            "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
        }
        (OUT_ROOT / "E3A_build_summary.json").write_text(json.dumps(overall, indent=2) + "\n")
        print("OVERALL", "PASS" if overall["overall_pass"] else "FAIL", flush=True)
        if not overall["overall_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
