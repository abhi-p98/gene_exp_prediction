#!/usr/bin/env python3
"""Build MIX-HIC-ready epigenomic inputs (5000, 2) = [ATAC, DNase] with log2(x+1).

Follows foundation_tools/MIX-HIC/expression_prediction/multimodal/generate_data_tss_100bp.py
defaults: resolution=5000, width=25 → ±250 kb → 2500×100-bp bins per arm → concat (5000, 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig


RESOLUTION = 5000
WIDTH = 25  # bins each side
ARM_BP = 2 * WIDTH * RESOLUTION  # 250_000
N_BINS_ARM = 2 * WIDTH * 50  # 2500  (100-bp bins)
CHANNEL_ORDER = ["ATAC", "DNase"]


def tss_window(tss_bin: int) -> tuple[int, int]:
    start = (tss_bin - WIDTH) * RESOLUTION
    end = (tss_bin + WIDTH) * RESOLUTION
    return start, end


def extract_100bp_means(bw: pyBigWig.pyBigWig, chrom: str, start: int, end: int) -> np.ndarray:
    """Return (2500,) mean signal in 100-bp bins; NaN→0. Matches generateATAC_new reshape/mean."""
    chroms = bw.chroms() or {}
    if chrom not in chroms:
        raise KeyError(f"{chrom} missing from bigWig")
    clen = int(chroms[chrom])
    if start < 0 or end > clen or end - start != ARM_BP:
        raise ValueError(f"invalid window {chrom}:{start}-{end} (clen={clen})")
    vals = np.array(bw.values(chrom, start, end), dtype=np.float64)
    vals[np.isnan(vals)] = 0.0
    return vals.reshape(N_BINS_ARM, RESOLUTION // 50).mean(axis=1)


def build_epi_vector(atac_bw: str, dnase_bw: str, chrom: str, tss: int) -> dict:
    tss_bin = int(tss) // RESOLUTION
    start, end = tss_window(tss_bin)
    with pyBigWig.open(atac_bw) as a, pyBigWig.open(dnase_bw) as d:
        atac = extract_100bp_means(a, chrom, start, end)
        dnase = extract_100bp_means(d, chrom, start, end)
    # one arm (2500, 2); duplicate for x=y concat → (5000, 2)
    arm = np.stack([atac, dnase], axis=1)  # (2500, 2)
    epi = np.concatenate([arm, arm], axis=0)  # (5000, 2)
    epi_log = np.log2(epi + 1.0)
    return {
        "chrom": chrom,
        "tss": int(tss),
        "tss_bin": tss_bin,
        "interval_start": start,
        "interval_end": end,
        "channel_order": CHANNEL_ORDER,
        "epi_raw_100bp": epi.astype(np.float32),
        "epi_input": epi_log.astype(np.float32),  # model-facing after log2(x+1)
        "shape": list(epi_log.shape),
        "finite": bool(np.isfinite(epi_log).all()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--assembly", required=True)
    ap.add_argument("--atac-bw", required=True)
    ap.add_argument("--dnase-bw", required=True)
    ap.add_argument("--genes", required=True, help="parquet/csv with chrom,tss,gene_id columns")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    genes = pd.read_parquet(args.genes) if args.genes.endswith(".parquet") else pd.read_csv(args.genes)
    # normalize columns
    colmap = {c.lower(): c for c in genes.columns}
    chrom_c = colmap.get("chrom") or colmap.get("chr") or colmap.get("chromosome")
    tss_c = colmap.get("tss") or colmap.get("tss_pos") or colmap.get("start")
    gene_c = colmap.get("gene_id") or colmap.get("canonical_gene_id") or colmap.get("gene")
    if not all([chrom_c, tss_c, gene_c]):
        raise SystemExit(f"need chrom/tss/gene_id columns; got {list(genes.columns)}")

    records = []
    n_ok = n_fail = 0
    for i, row in genes.iterrows():
        if args.limit and n_ok >= args.limit:
            break
        chrom = str(row[chrom_c])
        if not chrom.startswith("chr"):
            chrom = f"chr{chrom}"
        try:
            rec = build_epi_vector(args.atac_bw, args.dnase_bw, chrom, int(row[tss_c]))
            gene_id = str(row[gene_c])
            locus_id = f"{chrom}:{rec['tss_bin']}"
            path = out / f"{gene_id.replace('/', '_')}.npz"
            np.savez_compressed(
                path,
                epi_input=rec["epi_input"],
                epi_raw_100bp=rec["epi_raw_100bp"],
                channel_order=np.array(CHANNEL_ORDER),
                chrom=chrom,
                tss=rec["tss"],
                tss_bin=rec["tss_bin"],
                interval_start=rec["interval_start"],
                interval_end=rec["interval_end"],
                gene_id=gene_id,
                locus_id=locus_id,
                atac_bw=args.atac_bw,
                dnase_bw=args.dnase_bw,
                assembly=args.assembly,
                cell=args.cell,
                log_transform="log2(x+1)",
                preprocessing_version="E0_v1",
            )
            records.append(
                {
                    "gene_id": gene_id,
                    "locus_id": locus_id,
                    "chrom": chrom,
                    "tss": rec["tss"],
                    "path": str(path),
                    "finite": rec["finite"],
                    "shape": rec["shape"],
                }
            )
            n_ok += 1
        except Exception as e:
            n_fail += 1
            records.append({"gene_id": str(row[gene_c]), "error": str(e)})

    man = {
        "cell": args.cell,
        "assembly": args.assembly,
        "atac_bw": args.atac_bw,
        "dnase_bw": args.dnase_bw,
        "channel_order": CHANNEL_ORDER,
        "tensor_shape": [5000, 2],
        "resolution": RESOLUTION,
        "width": WIDTH,
        "log_transform": "log2(x+1)",
        "n_ok": n_ok,
        "n_fail": n_fail,
        "records": records,
    }
    (out / "cohort_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("cell", "n_ok", "n_fail", "channel_order", "tensor_shape")}, indent=2))


if __name__ == "__main__":
    main()
