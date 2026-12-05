#!/usr/bin/env python3
"""Extract MIX-HIC E-S embeddings (batch_first encoder) aligned to feature-store meta.

Writes external overlays:
  {overlays}/es_E/{encoder_id}/{species}/E.npy
  {overlays}/es_E/{encoder_id}/{species}/row_alignment.parquet
  {overlays}/es_E/{encoder_id}/{species}/manifest.json

Encoding uses full species store order at batch_size=64 (batch composition matters).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from extraction.bootstrap import ensure_sys_path
from extraction.config import mixhic_paths

ensure_sys_path()

EPI_SHAPE = (5000, 2)
CHANNEL_ORDER = ("ATAC", "DNase")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def e0_paths(cell: str) -> tuple[Path, Path, Path]:
    d = Path(mixhic_paths()["e0_cache"]) / cell
    return d / "loci.parquet", d / "epi_inputs.npz", d / "cohort_manifest.json"


def load_e0_cell(cell: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    loci_p, epi_p, man_p = e0_paths(cell)
    if not loci_p.is_file() or not epi_p.is_file():
        raise FileNotFoundError(f"E0 missing for {cell}: {loci_p} / {epi_p}")
    loci = pd.read_parquet(loci_p)
    z = np.load(epi_p, allow_pickle=True)
    epi = np.asarray(z["epi_input"], dtype=np.float32)
    man = json.loads(man_p.read_text()) if man_p.is_file() else {}
    if tuple(epi.shape[1:]) != EPI_SHAPE:
        raise ValueError(f"{cell} epi shape {epi.shape}, expected (*, {EPI_SHAPE})")
    if len(loci) != len(epi):
        raise ValueError(f"{cell} loci/epi length mismatch")
    if "channel_order" in z.files:
        order = tuple(str(x) for x in z["channel_order"])
        if order != CHANNEL_ORDER:
            raise ValueError(f"{cell} channel_order {order} != {CHANNEL_ORDER}")
    return loci, epi, man


def build_epi_matrix(meta: pd.DataFrame) -> np.ndarray:
    """Align E0 epi to feature-store rows (gene_id/locus_id, then gene_symbol/locus_id)."""
    n = len(meta)
    out = np.zeros((n, 5000, 2), dtype=np.float32)
    matched = 0
    has_symbol = "gene_symbol" in meta.columns
    for cell, idx in meta.groupby("biosample").groups.items():
        loci, epi_all, _ = load_e0_cell(str(cell))
        key_to_i = {
            (str(r.gene_id), str(r.locus_id)): pos
            for pos, (_, r) in enumerate(loci.iterrows())
        }
        for row_i in idx:
            r = meta.loc[row_i]
            key = (str(r.gene_id), str(r.locus_id))
            pos = key_to_i.get(key)
            if pos is None and has_symbol and pd.notna(r.gene_symbol):
                pos = key_to_i.get((str(r.gene_symbol), str(r.locus_id)))
            if pos is None:
                raise KeyError(f"Missing E0 for {cell} {key}")
            out[int(row_i)] = epi_all[pos]
            matched += 1
    if matched != n:
        raise RuntimeError(f"Matched {matched}/{n}")
    return out


@torch.no_grad()
def encode_all(model, epi: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(epi)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    chunks = []
    for (batch,) in loader:
        batch = batch.to(device)
        es = model.encode_epi(batch)["E_S"]
        chunks.append(es.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def resolve_checkpoint(encoder_id: str, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    cfg = mixhic_paths()
    root = Path(cfg["es_checkpoints"])
    candidates = [
        root / encoder_id / "best.pt",
        root / f"{encoder_id}.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No E-S checkpoint for encoder_id={encoder_id!r} under {root} "
        f"(expected {root / encoder_id / 'best.pt'})"
    )


def extract_one(
    *,
    encoder_id: str,
    species: str,
    checkpoint: Path,
    feature_store: Path,
    out_dir: Path,
    batch_size: int = 64,
    device: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    from extraction.mixhic.es_encoder import load_es_encoder_checkpoint

    out_dir.mkdir(parents=True, exist_ok=True)
    e_path = out_dir / "E.npy"
    align_path = out_dir / "row_alignment.parquet"
    man_path = out_dir / "manifest.json"
    if man_path.is_file() and e_path.is_file() and not force:
        return json.loads(man_path.read_text())

    store = feature_store / species
    meta = pd.read_parquet(store / "meta.parquet")
    epi = build_epi_matrix(meta)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_meta = load_es_encoder_checkpoint(checkpoint, device=dev)
    E = encode_all(model, epi, dev, batch_size=batch_size)
    if E.shape != (len(meta), 1024):
        raise RuntimeError(f"Bad E shape {E.shape}")
    if not np.isfinite(E).all():
        raise RuntimeError("Non-finite E-S embeddings")
    if not (np.linalg.norm(E, axis=1) > 0).all():
        raise RuntimeError("Zero-norm E-S row")

    np.save(e_path, E)
    align = meta[["row", "biosample", "gene_id", "locus_id", "chromosome"]].copy()
    if "gene_symbol" in meta.columns:
        align["gene_symbol"] = meta["gene_symbol"].astype(str)
    align.to_parquet(align_path, index=False)
    manifest = {
        "species": species,
        "encoder_id": encoder_id,
        "n_rows": len(meta),
        "shape": list(E.shape),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "ckpt_meta": {k: v for k, v in ckpt_meta.items() if k not in ("missing", "unexpected_ignored")},
        "feature_store_meta": str(store / "meta.parquet"),
        "batch_size": int(batch_size),
        "batch_first": True,
        "E_sha256": sha256_file(e_path),
        "mean": float(E.mean()),
        "std": float(E.std()),
        "finite": True,
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    from ge_gates.paths import feature_store_root

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder-id", required=True, help="Fold-mapped E-S encoder id")
    p.add_argument("--species", choices=("human", "mouse", "both"), default="both")
    p.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--all-encoders", action="store_true", help="Extract every encoder in fold_feature_map")
    args = p.parse_args(argv)

    from ge_gates.data.overlays import list_encoder_ids, overlay_es_dir

    encoders = list_encoder_ids() if args.all_encoders else [args.encoder_id]
    species_list = ["human", "mouse"] if args.species == "both" else [args.species]
    store = feature_store_root()
    results = {}
    for eid in encoders:
        ckpt = resolve_checkpoint(eid, args.checkpoint if not args.all_encoders else None)
        for sp in species_list:
            out = overlay_es_dir(eid, sp)
            results[f"{eid}/{sp}"] = extract_one(
                encoder_id=eid,
                species=sp,
                checkpoint=ckpt,
                feature_store=store,
                out_dir=out,
                batch_size=args.batch_size,
                device=args.device or None,
                force=args.force,
            )
            print(json.dumps({"encoder_id": eid, "species": sp, "out": str(out), "shape": results[f"{eid}/{sp}"]["shape"]}, indent=2))


if __name__ == "__main__":
    main()
