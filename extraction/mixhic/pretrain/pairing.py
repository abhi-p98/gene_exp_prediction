"""Pair E0 epi tensors with MIX-HIC-style (50,50) Hi-C patches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from extraction.mixhic.pretrain.hic_patches import accept_patch, extract_hic_patch, find_csr_dir
from extraction.mixhic.protocol import (
    EPI_SHAPE,
    MAP_SHAPE,
    cell_species_map,
    chrom_split_label,
    e0_cache_root,
    hic_file_map,
    pretrain_config_table,
)

E_PRETRAIN_CONFIGS = pretrain_config_table()
FOLD_ENCODER_MAP = {fk: cid for cid, cfg in E_PRETRAIN_CONFIGS.items() for fk in cfg["serves_folds"]}


def e0_paths(cell: str) -> tuple[Path, Path, Path]:
    d = e0_cache_root() / cell
    return d / "loci.parquet", d / "epi_inputs.npz", d / "cohort_manifest.json"


def load_e0_cell(cell: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    loci_p, epi_p, man_p = e0_paths(cell)
    if not loci_p.is_file() or not epi_p.is_file():
        raise FileNotFoundError(f"E0 missing for {cell}: {loci_p} / {epi_p}")
    loci = pd.read_parquet(loci_p)
    epi = np.asarray(np.load(epi_p)["epi_input"], dtype=np.float32)
    man = json.loads(man_p.read_text()) if man_p.is_file() else {}
    if tuple(epi.shape[1:]) != EPI_SHAPE:
        raise ValueError(f"{cell} epi shape {epi.shape}")
    if len(loci) != len(epi):
        raise ValueError(f"{cell} loci/epi length mismatch")
    return loci, epi, man


def build_locus_manifest(config_id: str) -> pd.DataFrame:
    cfg = E_PRETRAIN_CONFIGS[config_id]
    species_map = cell_species_map()
    hic_map = hic_file_map()
    rows = []
    for cell in cfg["cells"]:
        loci, _, man = load_e0_cell(cell)
        species = species_map.get(cell, cfg["species"])
        hic_ready = bool(find_csr_dir(cell)) or (cell in hic_map and hic_map[cell].is_file())
        hic_pref = "csr_KR" if find_csr_dir(cell) else ("hicstraw" if hic_ready else "missing")
        for pos, (_, r) in enumerate(loci.iterrows()):
            chrom = str(r["chrom"])
            split = chrom_split_label(species, chrom)
            role = None
            if split in cfg["eligible_chrom_splits"]:
                role = "train"
            elif split in cfg["val_chrom_splits"]:
                role = "val"
            rows.append(
                {
                    "config_id": config_id,
                    "cell": cell,
                    "species": species,
                    "row_index": int(pos),
                    "gene_id": str(r["gene_id"]),
                    "locus_id": str(r["locus_id"]),
                    "chrom": chrom,
                    "tss": int(r["tss"]),
                    "tss_bin": int(r["tss_bin"]),
                    "chrom_split": split,
                    "pair_role": role,
                    "hic_source_pref": hic_pref,
                    "hic_ready": hic_ready,
                    "e0_resolution": man.get("resolution"),
                    "e0_width": man.get("width"),
                    "e0_log": man.get("log_transform"),
                }
            )
    return pd.DataFrame(rows)


def iter_pairs(
    config_id: str,
    role: str = "train",
    max_samples: int | None = None,
    seed: int = 0,
) -> Iterator[dict[str, Any]]:
    cfg = E_PRETRAIN_CONFIGS[config_id]
    species_map = cell_species_map()
    rng = np.random.default_rng(seed)
    produced = 0
    for cell in cfg["cells"]:
        loci, epi_all, _ = load_e0_cell(cell)
        species = species_map.get(cell, cfg["species"])
        idxs = np.arange(len(loci))
        rng.shuffle(idxs)
        for i in idxs:
            r = loci.iloc[int(i)]
            chrom = str(r["chrom"])
            split = chrom_split_label(species, chrom)
            want = cfg["eligible_chrom_splits"] if role == "train" else cfg["val_chrom_splits"]
            if split not in want:
                continue
            try:
                mat, hic_meta = extract_hic_patch(cell, chrom, int(r["tss_bin"]))
            except Exception:  # noqa: BLE001
                continue
            if not accept_patch(mat):
                continue
            epi = np.asarray(epi_all[int(i)], dtype=np.float32)
            yield {
                "epi": epi,
                "map": mat,
                "meta": {
                    "config_id": config_id,
                    "cell": cell,
                    "species": species,
                    "gene_id": str(r["gene_id"]),
                    "chrom": chrom,
                    "tss_bin": int(r["tss_bin"]),
                    "row_index": int(i),
                    "role": role,
                    "hic": hic_meta,
                    "arm_dup_max_abs": float(np.max(np.abs(epi[:2500] - epi[2500:]))),
                    "map_shape": list(MAP_SHAPE),
                    "epi_shape": list(EPI_SHAPE),
                },
            }
            produced += 1
            if max_samples is not None and produced >= max_samples:
                return


def write_smoke_dataset(
    out_dir: Path,
    config_id: str = "human_all3_trainChrom",
    n_train: int = 32,
    n_val: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trains = list(iter_pairs(config_id, "train", max_samples=n_train, seed=seed))
    vals = list(iter_pairs(config_id, "val", max_samples=n_val, seed=seed + 1))
    if not trains:
        raise RuntimeError("No smoke training pairs produced")
    epi_tr = np.stack([x["epi"] for x in trains]).astype(np.float32)
    map_tr = np.stack([x["map"] for x in trains]).astype(np.float32)
    epi_va = np.stack([x["epi"] for x in vals]).astype(np.float32) if vals else np.zeros((0, *EPI_SHAPE), np.float32)
    map_va = np.stack([x["map"] for x in vals]).astype(np.float32) if vals else np.zeros((0, *MAP_SHAPE), np.float32)
    np.savez_compressed(out_dir / "smoke_train.npz", epi=epi_tr, map=map_tr)
    np.savez_compressed(out_dir / "smoke_val.npz", epi=epi_va, map=map_va)
    meta = {
        "config_id": config_id,
        "n_train": len(trains),
        "n_val": len(vals),
        "train_meta": [x["meta"] for x in trains],
        "val_meta": [x["meta"] for x in vals],
        "epi_contract": list(EPI_SHAPE),
        "map_contract": list(MAP_SHAPE),
    }
    (out_dir / "smoke_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
