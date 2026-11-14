#!/usr/bin/env python3
"""Phase E0: QC tracks, build MIX-HIC epi inputs, smoke + cross-cell checks."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

EPI = Path("/home/ap2781@unt.ad.unt.edu/abhishek/gene_exp/experiments/mixhic_epigenomic_preprocessing")
BASE = Path("/home/ap2781@unt.ad.unt.edu/abhishek/gene_exp/updated_datasets")

RESOLUTION = 5000
WIDTH = 25
ARM_BP = 2 * WIDTH * RESOLUTION  # 250000
N_BINS_ARM = 2 * WIDTH * 50  # 2500
CHANNEL_ORDER = ["ATAC", "DNase"]
LOG = "log2(x+1)"
VERSION = "E0_v1"

TRACKS = {
    "GM12878": {
        "assembly": "hg38",
        "species": "human",
        "atac": BASE / "human/gm12878/atac/processed/hg38_GM12878_atac_RPGC.bigWig",
        "dnase": BASE / "human/gm12878/dnase/processed/hg38_GM12878_dnase_RPGC.bigWig",
        "atac_note": "pooled_bioreps_ENCFF415FEC_ENCFF646NWY_RPGC",
        "dnase_note": "pooled_ENCFF593WBR_ENCFF658WKQ_ENCSR000EMT_RPGC",
        "genes": EPI / "manifests/human_genes_tss_hg38.csv",
        "atac_qualifier": None,
    },
    "K562": {
        "assembly": "hg38",
        "species": "human",
        "atac": BASE / "human/k562/atac/processed/hg38_K562_atac_RPGC.bigWig",
        "dnase": BASE / "human/k562/dnase/processed/hg38_K562_dnase_RPGC.bigWig",
        "atac_note": "pooled_bioreps_ENCFF445RUW_ENCFF778GYX_RPGC",
        "dnase_note": "single_rep_ENCFF205FNC_ENCSR000EOT_RPGC",
        "genes": EPI / "manifests/human_genes_tss_hg38.csv",
        "atac_qualifier": None,
    },
    "IMR90": {
        "assembly": "hg38",
        "species": "human",
        "atac": BASE / "human/imr90/atac/processed/hg38_IMR90_atac_RPGC.bigWig",
        "dnase": BASE / "human/imr90/dnase/processed/hg38_IMR90_dnase_RPGC.bigWig",
        "atac_note": "pooled_bioreps_ENCFF848XMR_ENCFF715NAV_RPGC",
        "dnase_note": "single_rep_ENCFF264LKY_ENCSR477RTP_RPGC",
        "genes": EPI / "manifests/human_genes_tss_hg38.csv",
        "atac_qualifier": None,
    },
    "ES_E14": {
        "assembly": "mm10",
        "species": "mouse",
        "atac": BASE / "mouse/es_e14/atac/processed/mm10_ESE14_atac_RPGC.bigWig",
        "dnase": BASE / "mouse/es_e14/dnase/processed/mm10_ESE14_dnase_RPGC.bigWig",
        "atac_note": "SRR7059148_bowtie2_mm10_RPGC",
        "dnase_note": "pooled_ENCFF178GUI_ENCFF562VBE_ENCSR000CMW_RPGC",
        "genes": EPI / "manifests/mouse_genes_tss_mm10.csv",
        "atac_qualifier": None,
    },
    "CH12LX": {
        "assembly": "mm10",
        "species": "mouse",
        "atac": BASE / "mouse/ch12lx/atac/processed/mm10_CH12LX_atac_pseudobulk_RPGC.bigWig",
        "dnase": BASE / "mouse/ch12lx/dnase/processed/mm10_CH12LX_dnase_RPGC.bigWig",
        "atac_note": "pseudobulk_txciATAC_GSE231708_RPGC",
        "dnase_note": "pooled_ENCFF668NSZ_ENCFF807CKC_ENCSR000CMQ_RPGC",
        "genes": EPI / "manifests/mouse_genes_tss_mm10.csv",
        "atac_qualifier": "pseudo-bulk ATAC",
    },
}


def tss_window(tss: int) -> tuple[int, int, int]:
    tss_bin = int(tss) // RESOLUTION
    start = (tss_bin - WIDTH) * RESOLUTION
    end = (tss_bin + WIDTH) * RESOLUTION
    return tss_bin, start, end


def extract_100bp_means(bw: pyBigWig.pyBigWig, chrom: str, start: int, end: int) -> np.ndarray:
    chroms = bw.chroms() or {}
    if chrom not in chroms:
        raise KeyError(f"{chrom} missing")
    clen = int(chroms[chrom])
    if start < 0 or end > clen or (end - start) != ARM_BP:
        raise ValueError(f"invalid window {chrom}:{start}-{end} clen={clen}")
    vals = np.array(bw.values(chrom, start, end), dtype=np.float64)
    vals[np.isnan(vals)] = 0.0
    return vals.reshape(N_BINS_ARM, RESOLUTION // 50).mean(axis=1)


def build_epi(atac_path: str, dnase_path: str, chrom: str, tss: int) -> dict:
    tss_bin, start, end = tss_window(tss)
    with pyBigWig.open(atac_path) as a, pyBigWig.open(dnase_path) as d:
        atac = extract_100bp_means(a, chrom, start, end)
        dnase = extract_100bp_means(d, chrom, start, end)
    arm = np.stack([atac, dnase], axis=1)  # (2500, 2) columns [ATAC, DNase]
    epi = np.concatenate([arm, arm], axis=0)  # x=y TSS arms → (5000, 2)
    epi_log = np.log2(epi + 1.0)
    return {
        "tss_bin": tss_bin,
        "interval_start": start,
        "interval_end": end,
        "epi_raw_100bp": epi.astype(np.float32),
        "epi_input": epi_log.astype(np.float32),
        "finite": bool(np.isfinite(epi_log).all()),
    }


def bw_stats(path: Path) -> dict:
    bw = pyBigWig.open(str(path))
    chroms = bw.chroms() or {}
    sizes = {k: int(v) for k, v in chroms.items()}
    prefs = [c for c in ["chr1", "chr2", "chr3", "chr10", "chrX"] if c in sizes]
    chunks = []
    for c in prefs:
        L = sizes[c]
        step = max(L // 80000, 1)
        chunks.append(np.array(bw.values(c, 0, L, numpy=True)[::step], dtype=np.float64))
    v = np.concatenate(chunks)
    f = np.isfinite(v)
    vf = v[f]
    out = {
        "path": str(path),
        "n_chroms": len(sizes),
        "chrom_sizes_sample": {k: sizes[k] for k in prefs},
        "finite_frac": float(f.mean()),
        "zero_frac": float((vf == 0).mean()) if vf.size else None,
        "min": float(vf.min()) if vf.size else None,
        "max": float(vf.max()) if vf.size else None,
        "mean": float(vf.mean()) if vf.size else None,
        "median": float(np.median(vf)) if vf.size else None,
        "p90": float(np.percentile(vf, 90)) if vf.size else None,
        "p95": float(np.percentile(vf, 95)) if vf.size else None,
        "p99": float(np.percentile(vf, 99)) if vf.size else None,
        "flag_collapsed": bool(vf.size and vf.max() == 0),
    }
    bw.close()
    return out


def atac_dnase_corr(atac: Path, dnase: Path, chrom="chr1", start=10_000_000, end=20_000_000) -> float | None:
    a = pyBigWig.open(str(atac))
    d = pyBigWig.open(str(dnase))
    try:
        if chrom not in (a.chroms() or {}) or chrom not in (d.chroms() or {}):
            return None
        av = np.array(a.values(chrom, start, end), dtype=np.float64)
        dv = np.array(d.values(chrom, start, end), dtype=np.float64)
        n = (end - start) // 100
        av = av[: n * 100].reshape(n, 100).mean(1)
        dv = dv[: n * 100].reshape(n, 100).mean(1)
        m = np.isfinite(av) & np.isfinite(dv)
        if m.sum() < 100:
            return None
        return float(np.corrcoef(av[m], dv[m])[0, 1])
    finally:
        a.close()
        d.close()


def _load_chrom_signal(bw_path: str, chrom: str) -> tuple[np.ndarray, int]:
    bw = pyBigWig.open(bw_path)
    clen = int(bw.chroms()[chrom])
    vals = np.array(bw.values(chrom, 0, clen), dtype=np.float32)
    bw.close()
    vals[np.isnan(vals)] = 0.0
    return vals, clen


def _epi_from_arrays(atac: np.ndarray, dnase: np.ndarray, clen: int, tss: int) -> dict | None:
    tss_bin, start, end = tss_window(tss)
    if start < 0 or end > clen or (end - start) != ARM_BP:
        return None
    a = atac[start:end].astype(np.float64).reshape(N_BINS_ARM, RESOLUTION // 50).mean(axis=1)
    d = dnase[start:end].astype(np.float64).reshape(N_BINS_ARM, RESOLUTION // 50).mean(axis=1)
    arm = np.stack([a, d], axis=1)
    epi = np.concatenate([arm, arm], axis=0)
    epi_log = np.log2(epi + 1.0)
    if not np.isfinite(epi_log).all():
        return None
    return {
        "tss_bin": tss_bin,
        "interval_start": start,
        "interval_end": end,
        "epi_input": epi_log.astype(np.float32),
    }


def process_cell(cell: str, meta: dict) -> dict:
    if not meta["atac"].exists() or not meta["dnase"].exists():
        return {"cell": cell, "status": "EXCLUDED", "reason": "missing track file(s)",
                "atac_exists": meta["atac"].exists(), "dnase_exists": meta["dnase"].exists()}

    out_dir = EPI / "cache" / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    qc = {
        "atac": bw_stats(meta["atac"]),
        "dnase": bw_stats(meta["dnase"]),
        "atac_dnase_corr_chr1_10_20Mb": atac_dnase_corr(meta["atac"], meta["dnase"]),
    }
    if qc["atac"]["flag_collapsed"] or qc["dnase"]["flag_collapsed"]:
        return {"cell": cell, "status": "EXCLUDED", "reason": "collapsed signal", "qc": qc}
    if qc["atac"]["finite_frac"] < 0.99 or qc["dnase"]["finite_frac"] < 0.99:
        return {"cell": cell, "status": "EXCLUDED", "reason": "non-finite track values", "qc": qc}

    genes = pd.read_csv(meta["genes"])
    epis = []
    meta_rows = []
    n_fail = 0
    for chrom, gdf in genes.groupby("chrom", sort=True):
        chrom = str(chrom)
        try:
            atac_arr, clen = _load_chrom_signal(str(meta["atac"]), chrom)
            dnase_arr, clen2 = _load_chrom_signal(str(meta["dnase"]), chrom)
            if clen != clen2:
                n_fail += len(gdf)
                continue
        except Exception:
            n_fail += len(gdf)
            continue
        for _, row in gdf.iterrows():
            rec = _epi_from_arrays(atac_arr, dnase_arr, clen, int(row["tss"]))
            if rec is None:
                n_fail += 1
                continue
            epis.append(rec["epi_input"])
            meta_rows.append(
                {
                    "gene_id": str(row["gene_id"]),
                    "locus_id": f"{chrom}:{rec['tss_bin']}",
                    "chrom": chrom,
                    "tss": int(row["tss"]),
                    "tss_bin": rec["tss_bin"],
                    "interval_start": rec["interval_start"],
                    "interval_end": rec["interval_end"],
                }
            )
        del atac_arr, dnase_arr

    if not epis:
        return {"cell": cell, "status": "EXCLUDED", "reason": "zero valid loci", "qc": qc, "n_fail": n_fail}

    epi_arr = np.stack(epis, axis=0)  # (N, 5000, 2)
    meta_df = pd.DataFrame(meta_rows)
    np.savez_compressed(
        out_dir / "epi_inputs.npz",
        epi_input=epi_arr,
        channel_order=np.array(CHANNEL_ORDER),
        gene_id=meta_df["gene_id"].to_numpy(),
        locus_id=meta_df["locus_id"].to_numpy(),
        chrom=meta_df["chrom"].to_numpy(),
        tss=meta_df["tss"].to_numpy(),
        tss_bin=meta_df["tss_bin"].to_numpy(),
        interval_start=meta_df["interval_start"].to_numpy(),
        interval_end=meta_df["interval_end"].to_numpy(),
    )
    meta_df.to_parquet(out_dir / "loci.parquet", index=False)
    man = {
        "cell": cell,
        "assembly": meta["assembly"],
        "species": meta["species"],
        "atac_bw": str(meta["atac"]),
        "dnase_bw": str(meta["dnase"]),
        "atac_note": meta["atac_note"],
        "dnase_note": meta["dnase_note"],
        "atac_qualifier": meta["atac_qualifier"],
        "channel_order": CHANNEL_ORDER,
        "tensor_shape_per_sample": [5000, 2],
        "log_transform": LOG,
        "preprocessing_version": VERSION,
        "resolution": RESOLUTION,
        "width": WIDTH,
        "arm_bp": ARM_BP,
        "window_definition": "TSS_bin ± width*resolution; x=y arms concatenated",
        "n_ok": int(len(meta_df)),
        "n_fail": int(n_fail),
        "qc": qc,
        "status": "PASS",
    }
    (out_dir / "cohort_manifest.json").write_text(json.dumps(man, indent=2))
    (EPI / "diagnostics" / f"qc_{cell}.json").write_text(json.dumps(qc, indent=2))
    return man


def smoke_test(cell: str, meta: dict, n: int = 3) -> dict:
    genes = pd.read_csv(meta["genes"]).head(50)
    # deterministic: first 3 genes on chr1 with valid windows
    picks = []
    for _, row in genes.iterrows():
        if str(row["chrom"]) != "chr1":
            continue
        try:
            r1 = build_epi(str(meta["atac"]), str(meta["dnase"]), str(row["chrom"]), int(row["tss"]))
            r2 = build_epi(str(meta["atac"]), str(meta["dnase"]), str(row["chrom"]), int(row["tss"]))
            identical = bool(np.allclose(r1["epi_input"], r2["epi_input"]))
            picks.append(
                {
                    "gene_id": str(row["gene_id"]),
                    "chrom": str(row["chrom"]),
                    "tss": int(row["tss"]),
                    "interval": [r1["interval_start"], r1["interval_end"]],
                    "shape": list(r1["epi_input"].shape),
                    "channel_order": CHANNEL_ORDER,
                    "raw_atac_mean": float(r1["epi_raw_100bp"][:, 0].mean()),
                    "raw_dnase_mean": float(r1["epi_raw_100bp"][:, 1].mean()),
                    "log_atac_mean": float(r1["epi_input"][:, 0].mean()),
                    "log_dnase_mean": float(r1["epi_input"][:, 1].mean()),
                    "finite": r1["finite"],
                    "deterministic_repeat": identical,
                    "hash": hashlib.md5(r1["epi_input"].tobytes()).hexdigest()[:12],
                }
            )
        except Exception as e:
            continue
        if len(picks) >= n:
            break
    return {"cell": cell, "smoke": picks}


def cross_cell(results: dict) -> dict:
    out = {}
    # human trio
    human = [c for c in ["GM12878", "K562", "IMR90"] if results.get(c, {}).get("status") == "PASS"]
    if len(human) >= 2:
        # compare first shared locus hashes via rebuild on same gene
        gene = pd.read_csv(TRACKS[human[0]]["genes"])
        gene = gene[gene.chrom == "chr1"].iloc[0]
        vecs = {}
        for c in human:
            r = build_epi(str(TRACKS[c]["atac"]), str(TRACKS[c]["dnase"]), str(gene.chrom), int(gene.tss))
            vecs[c] = r["epi_input"]
        comps = {}
        keys = list(vecs)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                comps[f"{a}_vs_{b}"] = {
                    "identical": bool(np.allclose(vecs[a], vecs[b])),
                    "corr": float(np.corrcoef(vecs[a].ravel(), vecs[b].ravel())[0, 1]),
                    "max_abs_diff": float(np.max(np.abs(vecs[a] - vecs[b]))),
                }
        out["human"] = {"gene_id": str(gene.gene_id), "tss": int(gene.tss), "comparisons": comps}
    mouse = [c for c in ["ES_E14", "CH12LX"] if results.get(c, {}).get("status") == "PASS"]
    if len(mouse) == 2:
        gene = pd.read_csv(TRACKS[mouse[0]]["genes"])
        gene = gene[gene.chrom == "chr1"].iloc[0]
        vecs = {}
        for c in mouse:
            r = build_epi(str(TRACKS[c]["atac"]), str(TRACKS[c]["dnase"]), str(gene.chrom), int(gene.tss))
            vecs[c] = r["epi_input"]
        a, b = mouse
        out["mouse"] = {
            "gene_id": str(gene.gene_id),
            "tss": int(gene.tss),
            "identical": bool(np.allclose(vecs[a], vecs[b])),
            "corr": float(np.corrcoef(vecs[a].ravel(), vecs[b].ravel())[0, 1]),
            "max_abs_diff": float(np.max(np.abs(vecs[a] - vecs[b]))),
        }
    return out


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else list(TRACKS)
    results = {}
    smokes = {}
    for cell in only:
        print(f"=== {cell} ===", flush=True)
        results[cell] = process_cell(cell, TRACKS[cell])
        print(json.dumps({k: results[cell].get(k) for k in ("cell", "status", "n_ok", "n_fail", "reason") if k in results[cell] or k == "status"}, indent=2), flush=True)
        if results[cell].get("status") == "PASS":
            smokes[cell] = smoke_test(cell, TRACKS[cell])
    cross = cross_cell(results)
    summary = {"results": results, "smoke": smokes, "cross_cell": cross,
               "channel_order": CHANNEL_ORDER, "tensor_shape": [5000, 2], "log_transform": LOG}
    (EPI / "diagnostics" / "E0_build_summary.json").write_text(json.dumps(summary, indent=2))
    print("WROTE", EPI / "diagnostics" / "E0_build_summary.json")


if __name__ == "__main__":
    main()
