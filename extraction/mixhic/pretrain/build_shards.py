#!/usr/bin/env python3
"""Build train/val paired shards for one E-S pretrain encoder config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.bootstrap import ensure_sys_path
from extraction.mixhic.pretrain.hic_patches import _load_csr, accept_patch, extract_hic_patch, find_csr_dir
from extraction.mixhic.pretrain.pairing import E_PRETRAIN_CONFIGS, load_e0_cell
from extraction.mixhic.protocol import EPI_SHAPE, MAP_SHAPE, chrom_split_label, shards_root

ensure_sys_path()


def build_role(config_id: str, role: str, *, allow_hicstraw: bool = True) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    cfg = E_PRETRAIN_CONFIGS[config_id]
    if cfg.get("prefer_kr_csr") and not allow_hicstraw:
        missing = [c for c in cfg["cells"] if find_csr_dir(c) is None]
        if missing:
            raise RuntimeError(
                f"{config_id} prefers KR CSR for cells {missing}; "
                "pass --allow-hicstraw or provide sparse_hic caches"
            )
    want = cfg["eligible_chrom_splits"] if role == "train" else cfg["val_chrom_splits"]
    epis, maps, metas = [], [], []
    reject = {"ok": 0, "reject_sparse_or_shape": 0, "extract_error": 0}
    for cell in cfg["cells"]:
        print(f"[shards] {config_id} {role} loading {cell}", flush=True)
        loci, epi_all, _ = load_e0_cell(cell)
        species = cfg["species"]
        loci = loci.copy()
        loci["_pos"] = np.arange(len(loci))
        loci["_split"] = [chrom_split_label(species, str(c)) for c in loci["chrom"]]
        sub = loci[loci["_split"].isin(want)]
        n_ok_cell = 0
        for chrom, g in sub.groupby("chrom", sort=False):
            chrom = str(chrom)
            print(f"[shards] {cell} {chrom} n={len(g)}", flush=True)
            for _, r in g.iterrows():
                i = int(r["_pos"])
                try:
                    mat, hic_meta = extract_hic_patch(cell, chrom, int(r["tss_bin"]))
                except Exception:  # noqa: BLE001
                    reject["extract_error"] += 1
                    continue
                if not accept_patch(mat):
                    reject["reject_sparse_or_shape"] += 1
                    continue
                reject["ok"] += 1
                n_ok_cell += 1
                epis.append(np.array(epi_all[i], dtype=np.float32, copy=True))
                maps.append(np.asarray(mat, dtype=np.float32))
                metas.append(
                    {
                        "cell": cell,
                        "gene_id": str(r["gene_id"]),
                        "locus_id": str(r["locus_id"]),
                        "chrom": chrom,
                        "tss_bin": int(r["tss_bin"]),
                        "row_index": i,
                        "role": role,
                        "hic_source": hic_meta.get("source"),
                        "hic_norm": hic_meta.get("normalization"),
                    }
                )
        print(f"[shards] {cell} accepted={n_ok_cell}", flush=True)
        _load_csr.cache_clear()
        del epi_all
    if not epis:
        raise RuntimeError(f"No accepted pairs for {config_id} role={role}")
    epi_arr = np.stack(epis).astype(np.float32)
    map_arr = np.stack(maps).astype(np.float32)
    assert epi_arr.shape[1:] == EPI_SHAPE
    assert map_arr.shape[1:] == MAP_SHAPE
    meta_df = pd.DataFrame(metas)
    stats = {
        "n_accepted": len(meta_df),
        "reject_counts": reject,
        "accept_rate": reject["ok"] / max(sum(reject.values()), 1),
        "cells": meta_df["cell"].value_counts().to_dict(),
        "chroms": sorted(meta_df["chrom"].unique().tolist()),
        "hic_sources": meta_df["hic_source"].value_counts().to_dict(),
        "hic_norms": meta_df["hic_norm"].value_counts().to_dict(),
    }
    return epi_arr, map_arr, meta_df, stats


def build_config_shards(config_id: str, out_dir: Path | None = None, *, allow_hicstraw: bool = True) -> dict:
    out = Path(out_dir) if out_dir else shards_root() / config_id
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"config_id": config_id, "roles": {}}
    for role in ("train", "val"):
        epi, amap, meta, stats = build_role(config_id, role, allow_hicstraw=allow_hicstraw)
        np.savez_compressed(out / f"{role}.npz", epi=epi, map=amap)
        meta.to_parquet(out / f"{role}_meta.parquet", index=False)
        summary["roles"][role] = stats
        print(json.dumps({"role": role, **stats}), flush=True)
    tr = set(summary["roles"]["train"]["chroms"])
    va = set(summary["roles"]["val"]["chroms"])
    summary["train_val_chrom_overlap"] = sorted(tr & va)
    summary["pass"] = summary["train_val_chrom_overlap"] == []
    summary["out_dir"] = str(out)
    (out / "shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-id", default="human_all3_trainChrom")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument(
        "--allow-hicstraw",
        action="store_true",
        default=True,
        help="Allow hicstraw SCALE when KR CSR is missing (default: on)",
    )
    p.add_argument("--require-kr-csr", action="store_true", help="Fail if KR CSR missing for prefer_kr_csr configs")
    args = p.parse_args(argv)
    allow = not args.require_kr_csr
    summary = build_config_shards(
        args.config_id,
        Path(args.out_dir) if args.out_dir else None,
        allow_hicstraw=allow,
    )
    print(json.dumps({"out_dir": summary["out_dir"], "pass": summary["pass"]}, indent=2))
    raise SystemExit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
