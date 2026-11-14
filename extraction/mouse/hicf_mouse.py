#!/usr/bin/env python3
"""Frozen HiCFoundation features for mouse ES-E14 / CH12.LX, mirroring human E4A exactly.

Same checkpoint, preprocessing (observed contacts, NONE normalization, 5 kb, TSS-centred
240x240 window, native genome-wide total_count), bf16 encoder, and the same outputs
(central_row [15,1024] = 15-token TSS row in genomic order; central_patch [1024] = token 7).

All caches are redirected under final_eval/mouse_prep/hicf/ so no shared cache file
(diagnostics/hicfoundation/total_count_cache.json, cache/hicfoundation_sparse/) is modified.

Phases: counts + sparse (CPU), extract (GPU), align + qc (CPU/GPU-optional).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extraction.bootstrap import ensure_sys_path
from extraction.config import hic_paths, mixhic_paths, mouse_paths, work_dir
ensure_sys_path()
_M = mouse_paths()
_MIX = mixhic_paths()
_H = hic_paths()
REPO = work_dir()
OUT = Path(_M["out_dir"]) / "hicf"

import ge_hic_pred.hicfoundation.preprocess as _pre  # noqa: E402
import ge_hic_pred.hicfoundation.sparse_cache as _sc  # noqa: E402

_pre.TOTAL_COUNT_CACHE = OUT / "total_count_cache.json"
_sc._persistent_root = lambda: OUT / "sparse"

import hicstraw  # noqa: E402
from scipy.sparse import coo_matrix, save_npz  # noqa: E402

from ge_hic_pred.constants import RESOLUTION_BP  # noqa: E402
from ge_hic_pred.hicfoundation import checkpoint as _ckpt_mod  # noqa: E402
DEFAULT_CHECKPOINT = Path(_H["checkpoint"])  # noqa: E402
from ge_hic_pred.hicfoundation.extract import ProductionExtractor, consolidate_shards  # noqa: E402
from ge_hic_pred.hicfoundation.inference import load_pretrained_model  # noqa: E402
from ge_hic_pred.hicfoundation.preprocess import (  # noqa: E402
    NORMALIZATION, compute_genome_total_count, format_model_input, load_total_count_cache, save_total_count_cache)
from ge_hic_pred.hicfoundation.sparse_cache import (  # noqa: E402
    ChromosomeSparseCache, _chrom_n_bins, _is_autosome_chrom, _load_chrom_coo, _symmetrize_coo, validate_sparse_cache)

MOUSE_E3A = Path(_MIX["e3a_out"]) / "mouse"
WINDOW = 240
GRID_TOKENS = WINDOW // 16
CELLS = ("ES_E14", "CH12LX")
COND = {c: f"mouse_{c}" for c in CELLS}
HIC_PATHS = {k: Path(v) for k, v in (_M.get("hic_files") or {}).items() if v}
if not HIC_PATHS:
    raise FileNotFoundError("Configure extraction.mouse.hic_files in paths.yaml")


def dump(name: str, obj) -> None:
    (OUT / "audits").mkdir(parents=True, exist_ok=True)
    (OUT / "audits" / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def load_meta() -> pd.DataFrame:
    m = pd.read_parquet(MOUSE_E3A / "metadata_primary.parquet")
    assert list(m["primary_row_index"]) == list(range(len(m)))
    assert (m["TSS"] // 5000).astype(str).eq(m["locus_id"].str.split(":").str[1]).all()
    return m


def locus_manifest(meta: pd.DataFrame) -> pd.DataFrame:
    u = (meta.sort_values(["chromosome", "TSS", "gene_id"]).drop_duplicates("locus_id", keep="first")
         .loc[:, ["locus_id", "chromosome", "TSS", "gene_id"]].rename(columns={"chromosome": "chr"}))
    u["bin5"] = (u["TSS"] // 5000).astype(np.int64)
    return u.sort_values(["chr", "bin5"]).reset_index(drop=True)


def audit_hic(cell: str) -> dict:
    path = HIC_PATHS[cell]
    hic = hicstraw.HiCFile(str(path))
    chroms = [(c.name, int(c.length)) for c in hic.getChromosomes() if c.name and c.name.lower() != "all"]
    auto = [n for n, _ in chroms if _is_autosome_chrom(n)]
    return {"cell_type": cell, "hic_path": str(path), "file_size_bytes": path.stat().st_size,
            "genome_hint_filename": "mm10" if "mm10" in path.name else "unknown",
            "genome_from_header": getattr(hic, "getGenomeID", lambda: None)(),
            "resolutions": list(hic.getResolutions()), "has_5kb": 5000 in hic.getResolutions(),
            "normalization": NORMALIZATION, "autosomes": auto, "n_autosomes": len(auto),
            "chrom_lengths": dict(chroms)}


def phase_prep(force: bool) -> None:
    rep = {}
    for c in CELLS:
        a = audit_hic(c)
        assert a["has_5kb"] and a["n_autosomes"] == 19, a
        tc = load_total_count_cache(COND[c])
        if tc is None or force:
            t0 = time.perf_counter()
            tc = compute_genome_total_count(HIC_PATHS[c], resolution_bp=RESOLUTION_BP)
            save_total_count_cache(COND[c], HIC_PATHS[c], tc)
            a["total_count_wall_sec"] = time.perf_counter() - t0
        a["total_count"] = tc
        a["sparse"] = build_sparse(c, force)
        rep[c] = a
        print(f"[{c}] total_count={tc:.4g} sparse={a['sparse'].get('action')}", flush=True)
    dump("prep.json", rep)


def build_sparse(cell: str, force: bool) -> dict:
    hic_path = HIC_PATHS[cell]
    dest = OUT / "sparse" / COND[cell] / f"{hic_path.stem}_{RESOLUTION_BP // 1000}kb_sparse"
    if (dest / "meta.pkl").is_file() and not force:
        cache = ChromosomeSparseCache.load_metadata(dest)
        r = validate_sparse_cache(cache, COND[cell], expected_total_count=load_total_count_cache(COND[cell]))
        return {**r, "action": "reused", "cache_dir": str(dest)}
    hic = hicstraw.HiCFile(str(hic_path))
    dest.mkdir(parents=True, exist_ok=True)
    n_bins, nnz = {}, 0
    for name in [c.name for c in hic.getChromosomes() if c.name and c.name.lower() != "all" and _is_autosome_chrom(c.name)]:
        coo = _load_chrom_coo(hic_path, name, RESOLUTION_BP)
        r, cc, d = _symmetrize_coo(coo.row, coo.col, coo.data)
        nb = _chrom_n_bins(hic, name, RESOLUTION_BP)
        sym = coo_matrix((d.astype(np.float32), (r, cc)), shape=(nb, nb), dtype=np.float32)
        key = f"chr{name}" if name.isdigit() else name
        save_npz(dest / f"{key}.npz", sym.tocoo())
        n_bins[key] = nb
        nnz += int(sym.nnz)
        print(f"  [{cell}] sparse {key} nnz={sym.nnz}", flush=True)
        del coo, sym, r, cc, d
    (dest / "meta.pkl").write_bytes(pickle.dumps({"hic_path": str(hic_path), "resolution_bp": RESOLUTION_BP, "n_bins": n_bins}))
    cache = ChromosomeSparseCache.load_metadata(dest)
    r = validate_sparse_cache(cache, COND[cell], expected_total_count=load_total_count_cache(COND[cell]))
    return {**r, "action": "built", "cache_dir": str(dest), "total_nnz": nnz}


def phase_extract(batch_size: int) -> None:
    man = locus_manifest(load_meta())
    rep = {}
    for c in CELLS:
        out_dir = OUT / "per_cell" / c / f"w{WINDOW}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ProductionExtractor(condition=COND[c], window_bins=WINDOW, device="cuda:0", use_bf16=True,
                                  batch_size=batch_size, num_workers=0, hic_path=HIC_PATHS[c],
                                  total_count=load_total_count_cache(COND[c]), out_dir=out_dir,
                                  output_suffix=f"w{WINDOW}")
        t0 = time.perf_counter()
        run = ext.run(man, resume=True)
        cons = consolidate_shards(out_dir, man, WINDOW)
        rep[c] = {"out_dir": str(out_dir), "wall_sec": time.perf_counter() - t0, "run": run,
                  "consolidate": cons, "n_manifest_loci": len(man)}
        print(f"[{c}] extracted {len(man)} loci in {rep[c]['wall_sec']:.0f}s", flush=True)
    dump("extract.json", rep)


def phase_align() -> None:
    meta = load_meta()
    man = locus_manifest(meta)
    n = len(meta)
    central_row = np.full((n, GRID_TOKENS, 1024), np.nan, dtype=np.float16)
    central_patch = np.full((n, 1024), np.nan, dtype=np.float16)
    status = np.array(["missing"] * n, dtype=object)
    per_cell = {}
    for c in CELLS:
        d = OUT / "per_cell" / c / f"w{WINDOW}"
        cr = torch.load(d / "central_row.pt", map_location="cpu", weights_only=False).numpy()
        cp = torch.load(d / "central_patch.pt", map_location="cpu", weights_only=False).numpy()
        ids = json.loads((d / "locus_ids.json").read_text())
        assert ids == man["locus_id"].tolist()
        bounds = json.loads((d / "bounds.json").read_text()) if (d / "bounds.json").is_file() else None
        idx = {lid: i for i, lid in enumerate(ids)}
        rows = np.where(meta["cell_type"].to_numpy() == c)[0]
        j = np.array([idx[l] for l in meta["locus_id"].to_numpy()[rows]])
        central_row[rows] = cr[j].astype(np.float16)
        central_patch[rows] = cp[j].astype(np.float16)
        st = np.array([bounds[k].get("embedding_status", "encoded") for k in j] if bounds else ["encoded"] * len(j), dtype=object)
        fin = np.isfinite(central_patch[rows].astype(np.float32)).all(axis=1)
        st[(st == "encoded") & ~fin] = "nonfinite"
        status[rows] = st
        per_cell[c] = {"n_rows": int(len(rows)), "n_unique_loci": len(ids),
                       "status_counts": {k: int(v) for k, v in pd.Series(st).value_counts().items()}}
    (OUT / "mouse").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "mouse" / "embeddings_primary.npz", central_row=central_row, central_patch=central_patch,
             primary_row_index=np.arange(n), sample_id=meta["sample_id"].astype(str).to_numpy(),
             locus_id=meta["locus_id"].astype(str).to_numpy(), gene_id=meta["gene_id"].astype(str).to_numpy(),
             chromosome=meta["chromosome"].astype(str).to_numpy(), TSS=meta["TSS"].to_numpy(np.int64),
             cell_type=meta["cell_type"].astype(str).to_numpy(), embedding_status=status.astype(str))
    enc = status == "encoded"
    cpf = central_patch.astype(np.float32)
    es, ch = (meta["cell_type"].to_numpy() == "ES_E14"), (meta["cell_type"].to_numpy() == "CH12LX")
    key_es = meta.loc[es, ["gene_id", "locus_id"]].agg("|".join, axis=1).to_numpy()
    key_ch = meta.loc[ch, ["gene_id", "locus_id"]].agg("|".join, axis=1).to_numpy()
    paired = bool((key_es == key_ch).all())
    diff = float((np.abs(cpf[es] - cpf[ch]).max(axis=1) > 0).mean()) if paired else None
    rep = {"n_rows": n, "central_row_shape": list(central_row.shape), "central_patch_shape": list(central_patch.shape),
           "n_encoded": int(enc.sum()), "n_non_encoded": int((~enc).sum()), "per_cell": per_cell,
           "token7_equals_central_patch": bool(np.array_equal(central_row[:, GRID_TOKENS // 2, :][enc], central_patch[enc])),
           "all_encoded_finite": bool(np.isfinite(cpf[enc]).all()),
           "zero_norm_encoded_rows": int((np.linalg.norm(cpf[enc], axis=1) == 0).sum()),
           "biosample_rows_paired_by_gene_locus": paired,
           "frac_rows_differ_between_biosamples": diff}
    dump("align.json", rep)
    print(json.dumps(rep, indent=2), flush=True)


def phase_determinism() -> None:
    """Re-encode one non-empty window twice (as in E4A QC). mm10 chr1 < 3 Mb is an assembly gap, so the
    human probe bin (chr1:400) is empty in mouse; use the first chr1 cohort locus instead."""
    c = CELLS[0]
    bin5 = int(locus_manifest(load_meta()).query("chr == 'chr1'")["bin5"].iloc[0])
    cache = ChromosomeSparseCache.open(HIC_PATHS[c], COND[c])
    cache.load_chromosome("chr1")
    mat, _ = cache.extract_window("chr1", bin5, WINDOW)
    assert float(np.asarray(mat).sum()) > 0, "determinism probe window is empty"
    model = load_pretrained_model(DEFAULT_CHECKPOINT, window_bins=WINDOW, device="cuda:0")
    x = format_model_input(mat).unsqueeze(0).to("cuda:0")
    tc = torch.tensor([load_total_count_cache(COND[c])], dtype=torch.float32, device="cuda:0")
    with torch.inference_mode():
        a, b = model(x, tc)[0].float().cpu(), model(x, tc)[0].float().cpu()
    dump("determinism.json", {"probe": f"chr1 bin5={bin5}", "max_abs_diff": float((a - b).abs().max()),
                              "finite": bool(torch.isfinite(a).all()), "shape": list(a.shape)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prep", "extract", "align", "determinism", "gpu_all"], required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.phase == "prep":
        phase_prep(a.force)
    elif a.phase == "extract":
        phase_extract(a.batch_size)
    elif a.phase == "align":
        phase_align()
    elif a.phase == "determinism":
        phase_determinism()
    else:
        phase_extract(a.batch_size)
        phase_determinism()
        phase_align()


if __name__ == "__main__":
    main()
