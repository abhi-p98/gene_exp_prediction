#!/usr/bin/env python3
"""Frozen ChromBERT mm10 region embeddings [768] for mouse E3A genes, mirroring
experiments/chrombert_phase2/scripts/extract_chrombert_caches.py (embedding manager, bf16 compute,
float16 storage). Regions come from the 1 kb TSS (source-BED midpoint) mapped with the human rule
(unique region with start <= TSS < end, no fallback).

Gated: refuses to run without --approved-tss-fix, because the 1 kb TSS replaces the E0 5 kb-floored
TSS and is a mouse preprocessing decision pending sign-off.

Also cross-checks extracted embeddings against ChromBERT's precomputed mm10_1kb_region_emb.npy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from extraction.bootstrap import ensure_sys_path
from extraction.config import foundation_tools_root, mouse_paths, work_dir
ensure_sys_path()
_M = mouse_paths()
REPO = work_dir()
MP = Path(_M["out_dir"])
DATA = MP / "chrombert_mm10"
CKPT = DATA / "checkpoint" / "mm10_5k_1kb_pretrain.ckpt"
HDF5 = DATA / "mm10_5k_1kb.hdf5"
MASK_TSV = DATA / "config" / "mm10_5k_mask_matrix.tsv"
REF_EMB = DATA / "reference" / "mm10_1kb_region_emb.npy"
CHROMBERT_SRC = foundation_tools_root() / "ChromBERT"
COHORT = MP / "cohort_lock" / "mouse_cohort_genes.parquet"
OUT = MP / "chrombert_mouse"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved-tss-fix", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    if not a.approved_tss_fix:
        raise SystemExit("mouse 1 kb TSS fix not approved; refusing to extract")
    OUT.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(CHROMBERT_SRC))
    import flash_attn  # noqa: F401
    from chrombert import ChromBERTConfig
    from chrombert.finetune.dataset.basic_dataset import BasicDataset
    from chrombert.finetune.dataset.dataset_config import DatasetConfig

    m = pd.read_parquet(COHORT).sort_values("cb_gene_index")
    assert m["cb_gene_index"].tolist() == list(range(len(m)))
    regions = m["build_region_index"].astype(np.int64).to_numpy()  # one row per cohort gene, cohort order (as human)
    print(f"cohort genes={len(m)} unique regions={len(np.unique(regions))}", flush=True)

    device = torch.device("cuda")
    ds = BasicDataset(DatasetConfig(kind="BasicDataset", hdf5_file=str(HDF5), batch_size=1, num_workers=0))
    model = ChromBERTConfig(genome="mm10", ckpt=str(CKPT), dropout=0.0).init_model()
    emb = model.get_embedding_manager(mtx_mask=str(MASK_TSV)).to(device).bfloat16().eval()

    out = np.zeros((len(regions), 768), dtype=np.float16)
    t0 = time.perf_counter()
    for s in range(0, len(regions), a.batch_size):
        items = [ds[int(i)] for i in regions[s:s + a.batch_size]]
        batch = {k: torch.stack([it[k] for it in items], 0).to(device) for k in ("input_ids", "position_ids")}
        with torch.no_grad():
            emb(batch)
            out[s:s + len(items)] = emb.get_region_embedding().float().cpu().numpy().astype(np.float16)
    wall = time.perf_counter() - t0

    with h5py.File(OUT / "chrombert_region_emb.hdf5", "w") as f:
        f.create_dataset("region_emb", data=out)
        f.create_dataset("build_region_index", data=regions)
        f.create_dataset("gene_id", data=m["gene_id"].astype(str).to_numpy().astype("S"))
        f.attrs.update({"genome": "mm10", "ckpt": str(CKPT), "storage_dtype": "float16", "compute_dtype": "bfloat16",
                        "row_order": "cb_gene_index of cohort_lock/mouse_cohort_genes.parquet"})

    ref = np.load(REF_EMB, mmap_mode="r")
    r = np.asarray(ref[regions], dtype=np.float32)
    x = out.astype(np.float32)
    cos = (x * r).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(r, axis=1) + 1e-12)
    rep = {"n_genes": int(len(m)), "n_unique_regions": int(len(np.unique(regions))), "shape": list(out.shape),
           "finite": bool(np.isfinite(x).all()), "zero_norm_rows": int((np.linalg.norm(x, axis=1) == 0).sum()),
           "wall_sec": wall, "reference_shape": list(ref.shape), "reference_dtype": str(ref.dtype),
           "vs_precomputed_reference": {"max_abs": float(np.abs(x - r).max()), "cosine_min": float(cos.min()),
                                        "cosine_median": float(np.median(cos))}}
    (OUT / "extract_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
