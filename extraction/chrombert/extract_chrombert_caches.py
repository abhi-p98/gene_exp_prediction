#!/usr/bin/env python3
"""Extract frozen ChromBERT region [768] + regulator [1073,768] caches for E3A-CB-COMMON genes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from phase2_paths import (
    CACHE_DIR,
    CHROMBERT_SRC,
    CKPT,
    COHORT_DIR,
    DIAG,
    HDF5,
    LOGS,
    MASK_TSV,
)


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype-probe-n", type=int, default=64, help="genes for fp16/bf16 vs fp32 probe")
    ap.add_argument("--storage-dtype", choices=("float16", "bfloat16"), default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--max-genes",
        type=int,
        default=None,
        help="Optional cap on genes to extract (integration smoke; default: all)",
    )
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DIAG.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(CHROMBERT_SRC))
    import chrombert
    import flash_attn
    from chrombert import ChromBERTConfig
    from chrombert.finetune.dataset.basic_dataset import BasicDataset
    from chrombert.finetune.dataset.dataset_config import DatasetConfig

    genes = pd.read_parquet(COHORT_DIR / "e3a_cb_common_genes.parquet").sort_values("cb_gene_index")
    assert genes["cb_gene_index"].tolist() == list(range(len(genes)))
    if args.max_genes is not None and args.max_genes > 0:
        genes = genes.iloc[: int(args.max_genes)].copy()
        genes["cb_gene_index"] = np.arange(len(genes), dtype=np.int64)
    n_genes = len(genes)
    build_indices = genes["build_region_index"].astype(int).to_numpy()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device} n_genes={n_genes} storage={args.storage_dtype}", flush=True)

    ds = BasicDataset(DatasetConfig(kind="BasicDataset", hdf5_file=str(HDF5), batch_size=1, num_workers=0))
    mc = ChromBERTConfig(genome="hg38", ckpt=str(CKPT), dropout=0.0)
    model = mc.init_model()
    model_emb = model.get_embedding_manager(mtx_mask=str(MASK_TSV)).to(device)
    if device.type == "cuda":
        model_emb = model_emb.bfloat16()
    model_emb.eval()

    # Infer dims from one forward
    item = ds[int(build_indices[0])]
    batch0 = {
        "input_ids": item["input_ids"].unsqueeze(0).to(device),
        "position_ids": item["position_ids"].unsqueeze(0).to(device),
    }
    with torch.no_grad():
        reg = model_emb(batch0)
        region = model_emb.get_region_embedding()
    n_reg, hidden = int(reg.shape[1]), int(reg.shape[2])
    assert region.shape[-1] == hidden == 768
    print(f"dims regulators={n_reg} hidden={hidden}", flush=True)

    # --- dtype probe (fp32 reference on CPU-cast outputs) ---
    probe_n = min(args.dtype_probe_n, n_genes)
    probe_idx = build_indices[:probe_n]

    def run_batch(indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        items = [ds[i] for i in indices]
        batch = {
            "input_ids": torch.stack([it["input_ids"] for it in items], 0).to(device),
            "position_ids": torch.stack([it["position_ids"] for it in items], 0).to(device),
        }
        with torch.no_grad():
            reg_out = model_emb(batch)
            region_out = model_emb.get_region_embedding()
        return region_out.float().cpu(), reg_out.float().cpu()

    # Reference: model already bf16 compute; treat float outputs as reference fp32
    ref_region, ref_reg = run_batch(probe_idx.tolist())
    # Simulate storage casts
    region_f16 = ref_region.half().float()
    reg_f16 = ref_reg.half().float()
    region_bf16 = ref_region.bfloat16().float()
    reg_bf16 = ref_reg.bfloat16().float()

    def err(a: torch.Tensor, b: torch.Tensor) -> dict:
        d = (a - b).abs()
        return {
            "max_abs": float(d.max()),
            "mean_abs": float(d.mean()),
            "rmse": float(torch.sqrt((a - b).pow(2).mean())),
        }

    dtype_probe = {
        "n_genes": probe_n,
        "compute_dtype_note": "ChromBERTEmbedding run in bfloat16 on GPU; reference is float32 cast of outputs",
        "float16_vs_ref": {
            "region": err(ref_region, region_f16),
            "regulator": err(ref_reg, reg_f16),
        },
        "bfloat16_vs_ref": {
            "region": err(ref_region, region_bf16),
            "regulator": err(ref_reg, reg_bf16),
        },
        "selected_storage_dtype": args.storage_dtype,
        "decision": (
            f"Use {args.storage_dtype} storage: max abs error vs fp32-cast reference is "
            f"region={err(ref_region, region_f16 if args.storage_dtype=='float16' else region_bf16)['max_abs']:.6g}, "
            f"regulator={err(ref_reg, reg_f16 if args.storage_dtype=='float16' else reg_bf16)['max_abs']:.6g}"
        ),
    }
    (DIAG / "chrombert_cache_dtype_probe.json").write_text(json.dumps(dtype_probe, indent=2))
    print(json.dumps(dtype_probe, indent=2), flush=True)

    storage_torch = torch.float16 if args.storage_dtype == "float16" else torch.bfloat16
    # numpy cannot store bfloat16 natively in hdf5 easily; for bf16 store as uint16 bit pattern or use float16.
    # Prefer float16 in HDF5 for portability.
    if args.storage_dtype == "bfloat16":
        print("NOTE: storing as float16 in HDF5 for portability after validating bf16 error; "
              "override with --storage-dtype float16 recommended.", flush=True)
        # Still allow user choice: store float16 cast of bf16 compute
        h5_dtype = np.float16
    else:
        h5_dtype = np.float16

    region_path = CACHE_DIR / "chrombert_region_emb.hdf5"
    reg_path = CACHE_DIR / "chrombert_regulator_emb.hdf5"

    t0 = time.time()
    n_done = 0
    with h5py.File(region_path, "w") as fr, h5py.File(reg_path, "w") as fg:
        dr = fr.create_dataset(
            "region_emb",
            shape=(n_genes, hidden),
            dtype=h5_dtype,
            chunks=(min(256, n_genes), hidden),
            compression="lzf",
        )
        dg = fg.create_dataset(
            "regulator_emb",
            shape=(n_genes, n_reg, hidden),
            dtype=h5_dtype,
            chunks=(1, n_reg, hidden),
            compression="lzf",
        )
        for f in (fr, fg):
            f.attrs["n_genes"] = n_genes
            f.attrs["n_regulators"] = n_reg
            f.attrs["hidden"] = hidden
            f.attrs["storage_dtype"] = "float16"
            f.attrs["ordering"] = "cb_gene_index ascending; matches e3a_cb_common_genes.parquet"
            f.attrs["checkpoint"] = str(CKPT)
            f.attrs["hdf5_cistrome"] = str(HDF5)
            f.attrs["mask"] = str(MASK_TSV)
            f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()

        fr.create_dataset("gene_id", data=np.asarray(genes["gene_id"].astype(str).to_numpy(), dtype="S64"))
        fr.create_dataset("build_region_index", data=build_indices.astype(np.int64))
        fr.create_dataset("cb_gene_index", data=genes["cb_gene_index"].to_numpy(dtype=np.int64))
        fg.create_dataset("gene_id", data=np.asarray(genes["gene_id"].astype(str).to_numpy(), dtype="S64"))
        fg.create_dataset("build_region_index", data=build_indices.astype(np.int64))
        fg.create_dataset("cb_gene_index", data=genes["cb_gene_index"].to_numpy(dtype=np.int64))

        bs = int(args.batch_size)
        for start in range(0, n_genes, bs):
            sl = slice(start, min(start + bs, n_genes))
            idxs = build_indices[sl].tolist()
            region_out, reg_out = run_batch(idxs)
            # cast to float16 for storage
            dr[sl] = region_out.half().numpy()
            dg[sl] = reg_out.half().numpy()
            n_done = sl.stop
            if start == 0 or n_done % 512 == 0 or n_done == n_genes:
                elapsed = time.time() - t0
                rate = n_done / max(elapsed, 1e-6)
                print(f"extracted {n_done}/{n_genes} ({rate:.2f} genes/s)", flush=True)

    elapsed = time.time() - t0
    region_bytes = region_path.stat().st_size
    reg_bytes = reg_path.stat().st_size

    # Sanity: reload first gene and compare to probe
    with h5py.File(region_path, "r") as fr, h5py.File(reg_path, "r") as fg:
        r0 = torch.from_numpy(np.asarray(fr["region_emb"][0], dtype=np.float32))
        g0 = torch.from_numpy(np.asarray(fg["regulator_emb"][0], dtype=np.float32))
    reload_err = {
        "region_max_abs_vs_probe0": float((r0 - region_f16[0]).abs().max()) if probe_n > 0 else None,
        "regulator_max_abs_vs_probe0": float((g0 - reg_f16[0]).abs().max()) if probe_n > 0 else None,
    }

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_genes": n_genes,
        "n_regulators": n_reg,
        "hidden": hidden,
        "storage_dtype": "float16",
        "compute": {
            "device": str(device),
            "torch": torch.__version__,
            "flash_attn": flash_attn.__version__,
            "chrombert_VERSION": getattr(chrombert, "VERSION", None),
            "model_amp": "bfloat16" if device.type == "cuda" else "float32",
        },
        "provenance": {
            "checkpoint": str(CKPT),
            "checkpoint_sha256": sha256_file(CKPT),
            "hdf5": str(HDF5),
            "mask": str(MASK_TSV),
            "genes_table": str(COHORT_DIR / "e3a_cb_common_genes.parquet"),
        },
        "files": {
            "region_emb": {
                "path": str(region_path),
                "shape": [n_genes, hidden],
                "bytes": region_bytes,
            },
            "regulator_emb": {
                "path": str(reg_path),
                "shape": [n_genes, n_reg, hidden],
                "bytes": reg_bytes,
            },
        },
        "throughput": {
            "seconds": elapsed,
            "genes_per_sec": n_genes / max(elapsed, 1e-6),
            "batch_size": bs,
        },
        "dtype_probe_path": str(DIAG / "chrombert_cache_dtype_probe.json"),
        "reload_check": reload_err,
        "ordering": "cb_gene_index 0..N-1 matching e3a_cb_common_genes.parquet",
    }
    man_path = CACHE_DIR / "chrombert_cache_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    (DIAG / "chrombert_cache_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)
    print("wrote", man_path)


if __name__ == "__main__":
    main()
