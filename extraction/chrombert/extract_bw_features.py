#!/usr/bin/env python3
"""Extract multi-scale ATAC/DNase RPGC features aligned to feature_store meta.parquet."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

from extraction.bootstrap import ensure_sys_path
from extraction.chrombert.access_pipeline import FEATURE_NAMES
from extraction.config import access_paths, chrombert_paths

ensure_sys_path()


def _extract_one_bw(task: tuple) -> tuple[str, str, str, np.ndarray]:
    species, bio, assay, bw_path, chroms, starts, ends = task
    n = len(starts)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    bw = pyBigWig.open(str(bw_path))
    clens = bw.chroms()

    for i in range(n):
        c = str(chroms[i])
        clen = int(clens[c])
        s = int(starts[i])
        e = int(ends[i])
        m = (s + e) // 2
        w0 = max(0, m - 5000)
        w1 = min(clen, m + 5000)
        raw = bw.values(c, w0, w1, numpy=True)
        vals = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        def wmean(a: int, b: int) -> float:
            aa = max(w0, a) - w0
            bb = min(w1, b) - w0
            if bb <= aa:
                return 0.0
            return float(vals[aa:bb].mean())

        f0 = wmean(m - 125, m + 125)
        f1 = wmean(m - 250, m + 250)
        f2 = wmean(s, e)
        f3 = max(wmean(s + k * 200, min(s + (k + 1) * 200, e)) for k in range(5))
        f4 = wmean(s - 1000, s)
        f5 = wmean(e, e + 1000)
        f6 = wmean(m - 2000, m + 2000)
        f7 = float(vals.mean()) if len(vals) else 0.0
        out[i] = (f0, f1, f2, f3, f4, f5, f6, f7)

    rng = np.random.default_rng(42)
    probe = rng.choice(n, size=min(150, n), replace=False)
    diffs = []
    for i in probe:
        v = bw.stats(str(chroms[i]), int(starts[i]), int(ends[i]), type="mean", exact=True)[0]
        v = 0.0 if v is None else float(v)
        diffs.append(abs(float(out[i, 2]) - v))
    max_diff = float(max(diffs))
    bw.close()
    if max_diff > 1e-3:
        raise RuntimeError(f"Window extract vs pyBigWig.stats mismatch on {bw_path}: max_diff={max_diff}")
    return species, bio, assay, out


def _region_table(species: str) -> pd.DataFrame:
    from ge_gates.paths import feature_store_root

    cb = chrombert_paths()
    if species == "human":
        genes = pd.read_parquet(cb["cohort_dir"] / "e3a_cb_common_genes.parquet").sort_values("cb_gene_index")
        need = {"chromosome", "chrombert_start", "chrombert_end", "gene_id", "cb_gene_index"}
        if not need.issubset(genes.columns):
            raise RuntimeError(f"human cohort genes missing columns {need - set(genes.columns)}")
        return genes.reset_index(drop=True)
    # mouse: join region bed if provided via paths
    from extraction.config import mouse_paths

    mp = mouse_paths()
    genes = pd.read_parquet(Path(mp["out_dir"]) / "cohort_lock" / "mouse_cohort_genes.parquet").sort_values(
        "cb_gene_index"
    )
    if {"chrombert_start", "chrombert_end"}.issubset(genes.columns):
        return genes.reset_index(drop=True)
    raise RuntimeError(
        "mouse cohort genes lack chrombert_start/end; add them before BW extract "
        "(see extraction/mouse ChromBERT region bed join)"
    )


def main(argv: list[str] | None = None) -> None:
    from ge_gates.paths import feature_store_root

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--species", choices=("human", "mouse", "both"), default="both")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    tracks = access_paths()["tracks"]
    out_dir = Path(access_paths()["bw_features"])
    out_dir.mkdir(parents=True, exist_ok=True)
    species_list = ["human", "mouse"] if args.species == "both" else [args.species]
    report: dict = {"feature_names": FEATURE_NAMES}

    for species in species_list:
        store = feature_store_root() / species
        meta = pd.read_parquet(store / "meta.parquet")
        reg = _region_table(species)
        chroms_g = reg["chromosome"].astype(str).to_numpy()
        starts_g = reg["chrombert_start"].to_numpy(np.int64)
        ends_g = reg["chrombert_end"].to_numpy(np.int64)
        gene_ids_g = reg["gene_id"].astype(str).to_numpy()

        bios = sorted(set(meta["biosample"].astype(str)))
        tasks = []
        for bio in bios:
            if bio not in tracks:
                raise KeyError(f"paths.yaml extraction.mixhic.tracks missing biosample {bio}")
            tr = tracks[bio]
            sub = meta[meta["biosample"].astype(str) == bio].reset_index(drop=True)
            if len(sub) != len(reg):
                raise RuntimeError(f"{species}/{bio}: meta rows {len(sub)} != genes {len(reg)}")
            if not (sub["gene_id"].astype(str).to_numpy() == gene_ids_g).all():
                # allow cb_gene_index order match
                if "cb_gene_index" in sub.columns and not (
                    sub["cb_gene_index"].to_numpy() == reg["cb_gene_index"].to_numpy()
                ).all():
                    raise RuntimeError(f"{species}/{bio}: gene order mismatch vs ChromBERT regions")
            for assay, key in (("atac", "atac"), ("dnase", "dnase")):
                bw_path = tr.get(key)
                if not bw_path:
                    raise KeyError(f"tracks[{bio}].{key} missing")
                tasks.append((species, bio, assay, str(bw_path), chroms_g, starts_g, ends_g))

        results = {}
        with ProcessPoolExecutor(max_workers=max(1, len(tasks))) as pool:
            for sp, bio, assay, arr in pool.map(_extract_one_bw, tasks):
                results[(sp, bio, assay)] = arr
                print(f"done [{sp} {bio} {assay}] shape={arr.shape}", flush=True)

        n_store = len(meta)
        atac_full = np.zeros((n_store, len(FEATURE_NAMES)), dtype=np.float32)
        dnase_full = np.zeros((n_store, len(FEATURE_NAMES)), dtype=np.float32)
        for bio in bios:
            rows = np.flatnonzero((meta["biosample"].astype(str) == bio).to_numpy())
            atac_full[rows] = results[(species, bio, "atac")]
            dnase_full[rows] = results[(species, bio, "dnase")]

        out_npz = out_dir / f"{species}_bw_features.npz"
        np.savez_compressed(
            out_npz,
            atac=atac_full,
            dnase=dnase_full,
            feature_names=np.array(FEATURE_NAMES, dtype="U"),
            row=meta["row"].to_numpy(np.int64),
            biosample=meta["biosample"].astype(str).to_numpy().astype("U"),
            chromosome=meta["chromosome"].astype(str).to_numpy().astype("U"),
            gene_id=meta["gene_id"].astype(str).to_numpy().astype("U"),
            cb_gene_index=meta["cb_gene_index"].to_numpy(np.int64)
            if "cb_gene_index" in meta.columns
            else np.arange(n_store),
        )
        report[species] = {"output_npz": str(out_npz), "n_rows": n_store, "biosamples": bios}

    report["total_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "extract_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
