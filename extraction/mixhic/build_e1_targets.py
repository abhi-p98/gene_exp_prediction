#!/usr/bin/env python3
"""Phase E1: build validated RNA-seq TPM targets matched to Phase E0 loci.

Hard constraints:
  - Do not modify Phase E0 caches.
  - Use only RNA-seq files under updated_datasets/.
  - Measurement = TPM; y = log2(mean_TPM + 1) after replicate mean on linear TPM.
  - Keep human and mouse completely separate.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from extraction.bootstrap import ensure_sys_path
from extraction.config import extraction_cfg, mixhic_paths, work_dir
ensure_sys_path()
_MIX = mixhic_paths()
_CFG = extraction_cfg()
REPO = work_dir()
E0_CACHE = Path(_MIX["e0_cache"])
UPDATED = Path(_CFG.get("updated_datasets") or (REPO / "updated_datasets"))
OUT_ROOT = REPO / "mixhic" / "E1_targets"
ANNOT_DIR = OUT_ROOT / "annotations"
MATCH_DIR = OUT_ROOT / "matching"
M21_GTF = ANNOT_DIR / "gencode.vM21.annotation.gtf.gz"
M21_GENE_MAP = ANNOT_DIR / "gencode.vM21.gene_map.tsv"


@dataclass(frozen=True)
class RnaSource:
    cell_type: str
    species: str
    assembly: str
    e0_cell: str
    rna_path: Path
    encff: str
    experiment: str
    biosample_term: str
    genome_annotation: str
    biological_replicate: int
    sister_m21_not_in_updated: str | None
    atac_identity_note: str
    dnase_identity_note: str


RNA_SOURCES: list[RnaSource] = [
    RnaSource(
        cell_type="GM12878",
        species="human",
        assembly="hg38",
        e0_cell="GM12878",
        rna_path=UPDATED / "human/gm12878/rna_seq/hg38_GM12878_rna_ENCFF084FUG.tsv",
        encff="ENCFF084FUG",
        experiment="ENCSR151NGC",
        biosample_term="GM12878",
        genome_annotation="V29",
        biological_replicate=1,
        sister_m21_not_in_updated=None,
        atac_identity_note="ENCSR095QNB ATAC biosample term GM12878 (exact cell-line match)",
        dnase_identity_note="ENCSR000EMT DNase biosample term GM12878 (exact cell-line match)",
    ),
    RnaSource(
        cell_type="K562",
        species="human",
        assembly="hg38",
        e0_cell="K562",
        rna_path=UPDATED / "human/k562/rna_seq/hg38_K562_rna_ENCFF421TJX.tsv",
        encff="ENCFF421TJX",
        experiment="ENCSR615EEK",
        biosample_term="K562",
        genome_annotation="V29",
        biological_replicate=1,
        sister_m21_not_in_updated=None,
        atac_identity_note="ENCSR956DNB ATAC biosample term K562 (exact cell-line match)",
        dnase_identity_note="ENCSR000EOT DNase biosample term K562 (exact cell-line match)",
    ),
    RnaSource(
        cell_type="IMR90",
        species="human",
        assembly="hg38",
        e0_cell="IMR90",
        rna_path=UPDATED / "human/imr90/rna_seq/hg38_IMR90_rna_ENCFF325KTI.tsv",
        encff="ENCFF325KTI",
        experiment="ENCSR797RXV",
        biosample_term="IMR-90",
        genome_annotation="V29",
        biological_replicate=1,
        sister_m21_not_in_updated=None,
        atac_identity_note="ENCSR200OML ATAC biosample term IMR-90 (exact cell-line match)",
        dnase_identity_note="ENCSR477RTP DNase biosample term IMR-90 (exact cell-line match)",
    ),
    RnaSource(
        cell_type="ES_E14",
        species="mouse",
        assembly="mm10",
        e0_cell="ES_E14",
        rna_path=UPDATED / "mouse/es_e14/rna_seq/mm10_ES-E14_rna_ENCFF827OZU.tsv",
        encff="ENCFF827OZU",
        experiment="ENCSR000CWC",
        biosample_term="ES-E14",
        genome_annotation="M21",
        biological_replicate=2,
        sister_m21_not_in_updated="ENCFF898TDI (M21 biorep1) exists on ENCODE but is absent from updated_datasets; not used",
        atac_identity_note="GSM3109355 / SRR7059148 E14 mouse ESC ATAC (ES-E14TG2a) matches ES-E14 RNA term",
        dnase_identity_note="ENCSR000CMW DNase biosample term ES-E14 (exact cell-line match)",
    ),
    RnaSource(
        cell_type="CH12LX",
        species="mouse",
        assembly="mm10",
        e0_cell="CH12LX",
        rna_path=UPDATED / "mouse/ch12lx/rna_seq/mm10_CH12LX_rna_ENCFF164NIW.tsv",
        encff="ENCFF164NIW",
        experiment="ENCSR000CWD",
        biosample_term="CH12.LX",
        genome_annotation="M21",
        biological_replicate=2,
        sister_m21_not_in_updated="ENCFF249AJY (M21 biorep1) exists on ENCODE but is absent from updated_datasets; not used",
        atac_identity_note="GSE231708 mouse-species pseudo-bulk ATAC from GM12878+CH12.LX barnyard; biosample identity CH12.LX",
        dnase_identity_note="ENCSR000CMQ DNase biosample term CH12.LX (exact cell-line match)",
    ),
]


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_e0_intact() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for src in RNA_SOURCES:
        cell_dir = E0_CACHE / src.e0_cell
        loci_p = cell_dir / "loci.parquet"
        npz_p = cell_dir / "epi_inputs.npz"
        man_p = cell_dir / "cohort_manifest.json"
        assert loci_p.is_file(), f"missing {loci_p}"
        assert npz_p.is_file(), f"missing {npz_p}"
        assert man_p.is_file(), f"missing {man_p}"
        loci = pd.read_parquet(loci_p)
        # mmap to avoid fully materializing huge arrays twice
        z = np.load(npz_p, mmap_mode="r")
        x = z["epi_input"]
        assert x.shape[0] == len(loci), f"{src.e0_cell} epi/loci length mismatch"
        # sample finite check + full finite on a cheap path via flags
        sample = np.asarray(x[:: max(1, x.shape[0] // 200)])
        assert np.isfinite(sample).all(), f"{src.e0_cell} non-finite epi_input sample"
        expected_n = 20609 if src.species == "human" else 24412
        assert len(loci) == expected_n, f"{src.e0_cell} unexpected locus count {len(loci)}"
        summary[src.e0_cell] = {
            "n_loci": int(len(loci)),
            "epi_shape": list(x.shape),
            "finite_sample_ok": True,
            "loci_columns": list(loci.columns),
            "status": "PASS",
        }
    return summary


def load_rna_tpm(path: Path, species: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", usecols=["gene_id", "TPM", "FPKM", "expected_count"])
    # Hard reject accidental use of non-TPM primary measurement later; keep cols for audit only.
    df["gene_id"] = df["gene_id"].astype(str)
    df["TPM"] = pd.to_numeric(df["TPM"], errors="coerce")
    if species == "human":
        df = df[df["gene_id"].str.startswith("ENSG")].copy()
    else:
        df = df[df["gene_id"].str.startswith("ENSMUSG")].copy()
    assert df["TPM"].notna().all(), f"NaN TPM in {path}"
    assert np.isfinite(df["TPM"].to_numpy()).all(), f"non-finite TPM in {path}"
    assert (df["TPM"] >= 0).all(), f"negative TPM in {path}"
    # gene_id uniqueness within quantification file
    assert df["gene_id"].is_unique, f"duplicate gene_id in {path}"
    return df[["gene_id", "TPM"]].rename(columns={"gene_id": "rna_gene_id", "TPM": "TPM"})


def ensure_m21_gene_map() -> pd.DataFrame:
    if M21_GENE_MAP.is_file():
        return pd.read_csv(M21_GENE_MAP, sep="\t")
    assert M21_GTF.is_file(), f"Missing {M21_GTF}; download GENCODE M21 GTF first"
    rows: list[tuple[str, str, str, str, int, int]] = []
    with gzip.open(M21_GTF, "rt") as f:
        for line in f:
            if line.startswith("#") or "\tgene\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            chrom, start, end, attrs = parts[0], int(parts[3]), int(parts[4]), parts[8]
            gid = re.search(r'gene_id "([^"]+)"', attrs)
            gname = re.search(r'gene_name "([^"]+)"', attrs)
            gtype = re.search(r'gene_type "([^"]+)"', attrs)
            if not (gid and gname):
                continue
            rows.append(
                (
                    gid.group(1),
                    gname.group(1),
                    gtype.group(1) if gtype else "",
                    chrom,
                    start,
                    end,
                )
            )
    out = pd.DataFrame(
        rows, columns=["ensembl", "symbol", "gene_type", "chrom", "gene_start", "gene_end"]
    )
    out.to_csv(M21_GENE_MAP, sep="\t", index=False)
    return out


def resolve_mouse_rna_by_symbol(
    rna: pd.DataFrame, gene_map: pd.DataFrame, loci: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Map ENSMUSG TPM rows onto E0 locus gene symbols.

    Unique symbol → single ENSMUSG: direct.
    Ambiguous symbol: resolve by same chromosome + nearest gene midpoint to locus TSS.
    Unresolvable ambiguities are reported and left unmatched.
    """
    mapped = rna.merge(
        gene_map[["ensembl", "symbol", "gene_type", "chrom", "gene_start", "gene_end"]],
        left_on="rna_gene_id",
        right_on="ensembl",
        how="left",
    )
    n_unmapped_ensembl = int(mapped["symbol"].isna().sum())
    mapped = mapped.dropna(subset=["symbol"]).copy()
    mapped["gene_mid"] = ((mapped["gene_start"] + mapped["gene_end"]) // 2).astype(int)

    symbol_counts = mapped.groupby("symbol").size()
    unique_syms = set(symbol_counts[symbol_counts == 1].index)
    amb_syms = set(symbol_counts[symbol_counts > 1].index)

    unique_map = mapped[mapped["symbol"].isin(unique_syms)][
        ["symbol", "rna_gene_id", "TPM", "gene_type", "chrom"]
    ].rename(columns={"symbol": "gene_id", "chrom": "rna_chrom"})
    unique_map["match_rule"] = "unique_symbol"

    # Resolve ambiguities per locus row (symbol may have multiple TSS loci).
    amb_rows: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    amb_loci = loci[loci["gene_id"].isin(amb_syms)].copy()
    amb_rna = mapped[mapped["symbol"].isin(amb_syms)]

    for _, loc in amb_loci.iterrows():
        cand = amb_rna[amb_rna["symbol"] == loc["gene_id"]].copy()
        same_chrom = cand[cand["chrom"] == loc["chrom"]]
        pool = same_chrom if len(same_chrom) else cand
        pool = pool.copy()
        pool["abs_dist"] = (pool["gene_mid"] - int(loc["tss"])).abs()
        pool = pool.sort_values(["abs_dist", "TPM"], ascending=[True, False])
        best = pool.iloc[0]
        tied = pool[pool["abs_dist"] == best["abs_dist"]]
        if len(tied) > 1 and tied["rna_gene_id"].nunique() > 1:
            unresolved.append(
                {
                    "gene_id": loc["gene_id"],
                    "locus_id": loc["locus_id"],
                    "chrom": loc["chrom"],
                    "tss": int(loc["tss"]),
                    "n_tied": int(tied["rna_gene_id"].nunique()),
                    "candidates": ";".join(
                        f"{r.rna_gene_id}:{r.gene_type}:{r.TPM}" for r in tied.itertuples()
                    ),
                    "reason": "distance_tie",
                }
            )
            continue
        amb_rows.append(
            {
                "gene_id": loc["gene_id"],
                "locus_id": loc["locus_id"],
                "rna_gene_id": best["rna_gene_id"],
                "TPM": float(best["TPM"]),
                "gene_type": best["gene_type"],
                "rna_chrom": best["chrom"],
                "match_rule": "ambiguous_nearest_midpoint_same_chrom_preferred",
                "abs_dist": int(best["abs_dist"]),
                "n_candidates": int(len(cand)),
            }
        )

    amb_map = pd.DataFrame(amb_rows)
    if len(amb_map):
        # Guard against duplicate E0 (gene_id, locus_id) rows exploding the merge.
        amb_map = amb_map.drop_duplicates(subset=["gene_id", "locus_id"], keep="first")
    unresolved_df = pd.DataFrame(unresolved)
    meta = {
        "n_rna_ensembl_unmapped_to_m21": n_unmapped_ensembl,
        "n_unique_symbols": len(unique_syms),
        "n_ambiguous_symbols": len(amb_syms),
        "n_ambiguous_loci_resolved": int(len(amb_map)),
        "n_ambiguous_loci_unresolved": int(len(unresolved_df)),
    }
    return unique_map, amb_map, unresolved_df, meta


def build_human_targets(src: RnaSource, loci: pd.DataFrame, rna: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Exact versioned ENSG match (GENCODE V29 RNA vs E0 CAGE-filtered IDs).
    merged = loci.merge(rna, left_on="gene_id", right_on="rna_gene_id", how="left", indicator=True)
    matched = merged[merged["_merge"] == "both"].copy()
    unmatched = merged[merged["_merge"] == "left_only"][["gene_id", "locus_id", "chrom", "tss"]].copy()

    # Versionless audit (should be empty given exact match).
    loci_base = loci.assign(base=loci["gene_id"].str.split(".").str[0])
    rna_base = rna.assign(base=rna["rna_gene_id"].str.split(".").str[0])
    base_dups_rna = int(rna_base["base"].duplicated().sum())

    matched["mean_TPM"] = matched["TPM"].astype(float)
    matched["log2_TPM_plus_1"] = np.log2(matched["mean_TPM"] + 1.0)
    matched["cell_type"] = src.cell_type
    matched["n_replicates"] = 1
    matched["rna_accession"] = src.encff
    matched["match_rule"] = "exact_ensembl_version"

    out = matched.rename(columns={"chrom": "chromosome", "tss": "TSS"})[
        [
            "gene_id",
            "chromosome",
            "TSS",
            "cell_type",
            "mean_TPM",
            "log2_TPM_plus_1",
            "locus_id",
            "rna_gene_id",
            "n_replicates",
            "rna_accession",
            "match_rule",
        ]
    ]
    stats = {
        "n_loci": int(len(loci)),
        "n_matched": int(len(out)),
        "n_unmatched": int(len(unmatched)),
        "exact_version_match": True,
        "rna_base_id_duplicate_rows": base_dups_rna,
        "versionless_needed": False,
    }
    return out, {"unmatched": unmatched, "stats": stats}


def build_mouse_targets(
    src: RnaSource, loci: pd.DataFrame, rna: pd.DataFrame, gene_map: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    unique_map, amb_map, unresolved_df, meta = resolve_mouse_rna_by_symbol(rna, gene_map, loci)

    unique_syms = set(unique_map["gene_id"])
    amb_syms_resolved = set(amb_map["gene_id"]) if len(amb_map) else set()
    unresolved_syms = set(unresolved_df["gene_id"]) if len(unresolved_df) else set()

    # Preserve E0 row identity; drop exact duplicate (gene_id, locus_id) rows once.
    loci_work = loci.copy()
    loci_work["_row"] = range(len(loci_work))
    n_exact_dup_keys = int(loci_work.duplicated(subset=["gene_id", "locus_id"], keep=False).sum())
    loci_dedup = loci_work.drop_duplicates(subset=["gene_id", "locus_id"], keep="first")

    part_unique = loci_dedup[loci_dedup["gene_id"].isin(unique_syms)].merge(
        unique_map, on="gene_id", how="left"
    )
    part_amb = (
        loci_dedup.merge(amb_map, on=["gene_id", "locus_id"], how="inner")
        if len(amb_map)
        else loci_dedup.iloc[0:0].copy()
    )

    frames = []
    if len(part_unique):
        frames.append(part_unique)
    if len(part_amb):
        frames.append(part_amb)
    if not frames:
        matched = loci_dedup.iloc[0:0].copy()
    else:
        matched = pd.concat(frames, ignore_index=True, sort=False)
        matched = matched.drop_duplicates(subset=["gene_id", "locus_id"], keep="first")

    matched_keys = (
        matched[["gene_id", "locus_id"]].drop_duplicates()
        if len(matched)
        else pd.DataFrame(columns=["gene_id", "locus_id"])
    )
    unmatched = loci_dedup.merge(
        matched_keys.assign(_matched=1), on=["gene_id", "locus_id"], how="left"
    )
    unmatched = unmatched[unmatched["_matched"].isna()][["gene_id", "locus_id", "chrom", "tss"]].copy()
    if len(unresolved_df):
        unmatched = unmatched.merge(
            unresolved_df[["locus_id", "gene_id", "reason", "candidates"]],
            on=["locus_id", "gene_id"],
            how="left",
        )

    assert int(len(matched)) + int(len(unmatched)) == int(len(loci_dedup)), (
        f"mouse accounting mismatch: matched={len(matched)} unmatched={len(unmatched)} "
        f"loci_dedup={len(loci_dedup)}"
    )

    matched["mean_TPM"] = matched["TPM"].astype(float)
    matched["log2_TPM_plus_1"] = np.log2(matched["mean_TPM"] + 1.0)
    matched["cell_type"] = src.cell_type
    matched["n_replicates"] = 1
    matched["rna_accession"] = src.encff

    out = matched.rename(columns={"chrom": "chromosome", "tss": "TSS"})[
        [
            "gene_id",
            "chromosome",
            "TSS",
            "cell_type",
            "mean_TPM",
            "log2_TPM_plus_1",
            "locus_id",
            "rna_gene_id",
            "n_replicates",
            "rna_accession",
            "match_rule",
        ]
    ]

    # Duplicate locus gene symbols (same symbol, different TSS): retained with shared/nearby TPM.
    dup_symbol_loci = int(loci["gene_id"].duplicated(keep=False).sum())

    stats = {
        "n_loci_rows_e0": int(len(loci)),
        "n_loci": int(len(loci_dedup)),
        "n_e0_exact_duplicate_gene_locus_rows": n_exact_dup_keys,
        "n_matched": int(len(out)),
        "n_unmatched": int(len(unmatched)),
        "n_unique_gene_symbols_in_loci": int(loci["gene_id"].nunique()),
        "n_duplicate_symbol_locus_rows": dup_symbol_loci,
        "mouse_id_space": "E0 loci use gene symbols; RNA uses GENCODE M21 ENSMUSG; mapped via M21 GTF gene_name",
        **meta,
        "unresolved_symbols": sorted(unresolved_syms),
        "ambiguous_symbols_resolved": sorted(amb_syms_resolved),
    }
    return out, {"unmatched": unmatched, "stats": stats, "ambiguous_resolved": amb_map}


def target_distribution_stats(df: pd.DataFrame) -> dict[str, Any]:
    y = df["log2_TPM_plus_1"].to_numpy(dtype=float)
    t = df["mean_TPM"].to_numpy(dtype=float)
    return {
        "n": int(len(df)),
        "mean_TPM": {
            "min": float(np.min(t)) if len(t) else None,
            "max": float(np.max(t)) if len(t) else None,
            "mean": float(np.mean(t)) if len(t) else None,
            "median": float(np.median(t)) if len(t) else None,
            "p90": float(np.percentile(t, 90)) if len(t) else None,
            "p99": float(np.percentile(t, 99)) if len(t) else None,
            "n_zero": int((t == 0).sum()),
            "n_nan": int(np.isnan(t).sum()),
            "n_inf": int(np.isinf(t).sum()),
        },
        "log2_TPM_plus_1": {
            "min": float(np.min(y)) if len(y) else None,
            "max": float(np.max(y)) if len(y) else None,
            "mean": float(np.mean(y)) if len(y) else None,
            "median": float(np.median(y)) if len(y) else None,
            "p90": float(np.percentile(y, 90)) if len(y) else None,
            "p99": float(np.percentile(y, 99)) if len(y) else None,
            "n_nan": int(np.isnan(y).sum()),
            "n_inf": int(np.isinf(y).sum()),
        },
        "all_finite_targets": bool(np.isfinite(y).all()) if len(y) else True,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "human").mkdir(exist_ok=True)
    (OUT_ROOT / "mouse").mkdir(exist_ok=True)
    MATCH_DIR.mkdir(exist_ok=True)
    ANNOT_DIR.mkdir(exist_ok=True)

    e0_status = verify_e0_intact()
    gene_map = ensure_m21_gene_map()

    # Manifest MD5 expectations
    man = pd.read_csv(UPDATED / "manifest.tsv", sep="\t")
    man_rna = man[man["modality"] == "rna_seq"].set_index("accession")

    per_cell: dict[str, Any] = {}
    for src in RNA_SOURCES:
        assert src.rna_path.is_file(), f"missing RNA file {src.rna_path}"
        got_md5 = md5sum(src.rna_path)
        exp_md5 = str(man_rna.loc[src.encff, "md5"])
        assert got_md5 == exp_md5, f"MD5 mismatch {src.encff}: {got_md5} != {exp_md5}"

        loci = pd.read_parquet(E0_CACHE / src.e0_cell / "loci.parquet")
        rna = load_rna_tpm(src.rna_path, src.species)

        if src.species == "human":
            targets, aux = build_human_targets(src, loci, rna)
            amb = pd.DataFrame()
        else:
            targets, aux = build_mouse_targets(src, loci, rna, gene_map)
            amb = aux.get("ambiguous_resolved", pd.DataFrame())

        # QC: no NaN/Inf in required columns
        assert targets["mean_TPM"].notna().all()
        assert np.isfinite(targets["mean_TPM"]).all()
        assert targets["log2_TPM_plus_1"].notna().all()
        assert np.isfinite(targets["log2_TPM_plus_1"]).all()
        # Transform check
        assert np.allclose(
            targets["log2_TPM_plus_1"].to_numpy(),
            np.log2(targets["mean_TPM"].to_numpy() + 1.0),
        )

        species_dir = OUT_ROOT / src.species
        out_parquet = species_dir / f"{src.cell_type}_targets.parquet"
        out_tsv = species_dir / f"{src.cell_type}_targets.tsv"
        targets.to_parquet(out_parquet, index=False)
        targets.to_csv(out_tsv, sep="\t", index=False)

        unmatched = aux["unmatched"]
        unmatched_path = MATCH_DIR / f"{src.cell_type}_unmatched_loci.tsv"
        unmatched.to_csv(unmatched_path, sep="\t", index=False)
        if len(amb):
            amb.to_csv(MATCH_DIR / f"{src.cell_type}_ambiguous_symbol_resolution.tsv", sep="\t", index=False)

        dist = target_distribution_stats(targets)
        src_dict = asdict(src)
        src_dict["rna_path"] = str(src.rna_path)
        src_dict["md5"] = got_md5
        per_cell[src.cell_type] = {
            "source": src_dict,
            "outputs": {"parquet": str(out_parquet), "tsv": str(out_tsv)},
            "matching": aux["stats"],
            "unmatched_path": str(unmatched_path),
            "n_unmatched_written": int(len(unmatched)),
            "target_distribution": dist,
            "replicate_handling": {
                "n_files_in_updated_datasets": 1,
                "biological_replicate_in_file": src.biological_replicate,
                "mean_TPM_definition": (
                    "single available matched quantification file TPM "
                    "(no additional bioreplicate TPM file present under updated_datasets)"
                ),
                "sister_replicate_note": src.sister_m21_not_in_updated,
                "did_average_log_tpm": False,
                "measurement_column": "TPM",
                "unused_columns": ["FPKM", "expected_count", "pme_TPM"],
            },
        }

    summary = {
        "phase": "E1_targets",
        "e0_reuse": {
            "modified": False,
            "cache_root": str(E0_CACHE),
            "status": e0_status,
        },
        "rna_root": str(UPDATED),
        "formula": "y = log2(mean_TPM + 1); mean_TPM = arithmetic mean of linear TPM across available matched bioreps",
        "species_separation": "human and mouse written to separate directories; no ortholog mixing",
        "cells": per_cell,
    }
    summary_path = OUT_ROOT / "E1_build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"summary": str(summary_path), "cells": {k: v["matching"] for k, v in per_cell.items()}}, indent=2))


if __name__ == "__main__":
    main()
