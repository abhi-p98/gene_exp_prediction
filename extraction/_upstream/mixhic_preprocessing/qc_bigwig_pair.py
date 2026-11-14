#!/usr/bin/env python3
"""QC bigWig tracks for Phase E0."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pyBigWig


def sample_stats(bw_path: str, max_chroms: int = 5, sample_bins: int = 200000) -> dict:
    bw = pyBigWig.open(bw_path)
    chroms = bw.chroms() or {}
    sizes = {k: int(v) for k, v in chroms.items()}
    # prefer canonical chroms
    prefer = [c for c in sizes if c.startswith("chr") and c[3:].isdigit()]
    prefer = sorted(prefer, key=lambda x: int(x[3:]))[:max_chroms]
    if not prefer:
        prefer = list(sizes.keys())[:max_chroms]
    vals = []
    for c in prefer:
        L = sizes[c]
        # sample evenly
        n = min(sample_bins, L)
        step = max(L // n, 1)
        arr = np.array(bw.values(c, 0, L, numpy=True)[::step], dtype=np.float64)
        vals.append(arr)
    v = np.concatenate(vals)
    finite = np.isfinite(v)
    vf = v[finite]
    out = {
        "path": bw_path,
        "n_chroms": len(sizes),
        "chrom_sizes_head": {k: sizes[k] for k in list(sizes)[:8]},
        "sampled_chroms": prefer,
        "n_sampled": int(v.size),
        "finite_frac": float(finite.mean()) if v.size else None,
        "zero_frac": float((vf == 0).mean()) if vf.size else None,
        "min": float(vf.min()) if vf.size else None,
        "max": float(vf.max()) if vf.size else None,
        "mean": float(vf.mean()) if vf.size else None,
        "median": float(np.median(vf)) if vf.size else None,
        "p90": float(np.percentile(vf, 90)) if vf.size else None,
        "p95": float(np.percentile(vf, 95)) if vf.size else None,
        "p99": float(np.percentile(vf, 99)) if vf.size else None,
        "flag_collapsed": bool(vf.size and vf.max() == 0),
        "flag_nonfinite": bool(finite.mean() < 0.99) if v.size else True,
    }
    bw.close()
    return out


def corr_matched(atac: str, dnase: str, chrom: str = "chr1", start: int = 10_000_000, end: int = 20_000_000, bin_size: int = 100) -> float | None:
    a = pyBigWig.open(atac)
    d = pyBigWig.open(dnase)
    try:
        if chrom not in (a.chroms() or {}) or chrom not in (d.chroms() or {}):
            return None
        av = np.array(a.values(chrom, start, end), dtype=np.float64)
        dv = np.array(d.values(chrom, start, end), dtype=np.float64)
        n = (end - start) // bin_size
        av = av[: n * bin_size].reshape(n, bin_size).mean(1)
        dv = dv[: n * bin_size].reshape(n, bin_size).mean(1)
        m = np.isfinite(av) & np.isfinite(dv)
        if m.sum() < 100:
            return None
        return float(np.corrcoef(av[m], dv[m])[0, 1])
    finally:
        a.close()
        d.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atac", required=True)
    ap.add_argument("--dnase", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", required=True)
    args = ap.parse_args()
    report = {
        "cell": args.cell,
        "atac": sample_stats(args.atac),
        "dnase": sample_stats(args.dnase),
        "atac_dnase_corr_chr1_10_20Mb_100bp": corr_matched(args.atac, args.dnase),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] if k != "atac" else {x: report["atac"][x] for x in ("mean","median","p99","finite_frac","flag_collapsed")} for k in report}, indent=2))


if __name__ == "__main__":
    main()
