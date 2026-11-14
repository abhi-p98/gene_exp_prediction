"""Chromosome-level shard management for HiCFoundation extraction."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ge_hic_pred.hicfoundation.checkpoint import sha256_file


def shard_dir(out_dir: Path) -> Path:
    return out_dir / "shards"


def shard_done_path(out_dir: Path, chrom: str) -> Path:
    return shard_dir(out_dir) / f"{chrom}.done.json"


def shard_data_path(out_dir: Path, chrom: str) -> Path:
    return shard_dir(out_dir) / f"{chrom}.pt"


def write_shard_atomically(
    out_dir: Path,
    chrom: str,
    payload: dict[str, Any],
    meta: dict[str, Any],
) -> Path:
    """Write shard data + done marker atomically (temp file + os.replace)."""
    sdir = shard_dir(out_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    data_path = shard_data_path(out_dir, chrom)
    done_path = shard_done_path(out_dir, chrom)

    fd, tmp = tempfile.mkstemp(dir=sdir, suffix=".pt.tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, data_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    meta = {
        **meta,
        "chrom": chrom,
        "n_loci": len(payload["locus_ids"]),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_path": str(data_path),
    }
    fd2, tmp_done = tempfile.mkstemp(dir=sdir, suffix=".done.json.tmp")
    os.close(fd2)
    tmp_done_path = Path(tmp_done)
    try:
        tmp_done_path.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(tmp_done_path, done_path)
    finally:
        if tmp_done_path.exists() and not done_path.exists():
            tmp_done_path.unlink(missing_ok=True)
    return data_path


def validate_shard_data(data: dict[str, Any], expected_ids: list[str], grid_tokens: int) -> list[str]:
    """Return list of validation errors (empty if OK)."""
    errors: list[str] = []
    ids = data.get("locus_ids", [])
    if ids != expected_ids:
        errors.append(f"locus order mismatch: expected {len(expected_ids)} got {len(ids)}")
    if len(ids) != len(set(ids)):
        errors.append("duplicate locus_ids in shard")
    cr = data.get("central_row")
    cp = data.get("central_patch")
    if cr is None or cp is None:
        errors.append("missing central_row or central_patch")
        return errors
    if list(cr.shape) != [len(ids), grid_tokens, 1024]:
        errors.append(f"central_row shape {list(cr.shape)} != [{len(ids)}, {grid_tokens}, 1024]")
    if list(cp.shape) != [len(ids), 1024]:
        errors.append(f"central_patch shape {list(cp.shape)} != [{len(ids)}, 1024]")
    bounds = data.get("bounds", [])
    if len(bounds) != len(ids):
        errors.append(f"bounds count {len(bounds)} != n_loci {len(ids)}")
    nan_cr = torch.isnan(cr)
    nan_cp = torch.isnan(cp)
    if nan_cr.any() or nan_cp.any():
        for i in range(len(ids)):
            row_nan = bool(nan_cr[i].any()) or bool(nan_cp[i].any())
            if not row_nan:
                continue
            b = bounds[i] if i < len(bounds) else {}
            if not b.get("empty_window") and b.get("embedding_status") != "empty_window_no_encoder":
                errors.append(f"NaN in shard tensors at locus {ids[i]} without empty_window flag")
                break
    inf_cr = torch.isinf(cr)
    inf_cp = torch.isinf(cp)
    if inf_cr.any() or inf_cp.any():
        errors.append("Inf in shard tensors")
    return errors


def shard_is_complete(out_dir: Path, chrom: str, expected_ids: list[str], grid_tokens: int) -> bool:
    done = shard_done_path(out_dir, chrom)
    data_p = shard_data_path(out_dir, chrom)
    if not done.is_file() or not data_p.is_file():
        return False
    try:
        data = torch.load(data_p, map_location="cpu", weights_only=False)
        return not validate_shard_data(data, expected_ids, grid_tokens)
    except Exception:
        return False


def list_completed_chroms(out_dir: Path) -> set[str]:
    if not shard_dir(out_dir).is_dir():
        return set()
    return {p.stem for p in shard_dir(out_dir).glob("*.done.json")}


def consolidate_shards_ordered(
    out_dir: Path,
    manifest: pd.DataFrame,
    window_bins: int,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Merge chromosome shards in canonical manifest locus order.

    Rejects duplicate locus IDs across shards.
    """
    grid_tokens = window_bins // 16
    ordered_ids = manifest["locus_id"].tolist()
    id_to_idx = {lid: i for i, lid in enumerate(ordered_ids)}

    central_rows = [None] * len(ordered_ids)
    central_patches = [None] * len(ordered_ids)
    all_bounds: list[dict | None] = [None] * len(ordered_ids)
    seen: set[str] = set()
    shards_loaded: list[str] = []

    for chrom in sorted(manifest["chr"].unique()):
        data_p = shard_data_path(out_dir, chrom)
        if not data_p.is_file():
            raise FileNotFoundError(f"Missing shard for {chrom}: {data_p}")
        data = torch.load(data_p, map_location="cpu", weights_only=False)
        sub_ids = data["locus_ids"]
        dup = set(sub_ids) & seen
        if dup:
            raise ValueError(f"Duplicate locus_ids across shards: {sorted(dup)[:5]}")
        seen.update(sub_ids)
        errs = validate_shard_data(data, sub_ids, grid_tokens)
        if errs:
            raise ValueError(f"Shard {chrom} invalid: {errs}")
        for i, lid in enumerate(sub_ids):
            j = id_to_idx[lid]
            central_rows[j] = data["central_row"][i]
            central_patches[j] = data["central_patch"][i]
            all_bounds[j] = data["bounds"][i]
        shards_loaded.append(chrom)

    if None in central_rows:
        missing = sum(1 for x in central_rows if x is None)
        raise ValueError(f"Manifest has {missing} loci not present in shards")

    central_row = torch.stack(central_rows, dim=0)
    central_patch = torch.stack(central_patches, dim=0)
    bounds_out = [b for b in all_bounds if b is not None]

    torch.save(central_row, out_dir / "central_row.pt")
    torch.save(central_patch, out_dir / "central_patch.pt")
    (out_dir / "locus_ids.json").write_text(json.dumps(ordered_ids, indent=2) + "\n")
    (out_dir / "bounds.json").write_text(json.dumps(bounds_out) + "\n")

    meta = {
        "n_loci": len(ordered_ids),
        "duplicate_ids": 0,
        "central_row_shape": list(central_row.shape),
        "central_patch_shape": list(central_patch.shape),
        "dtype": str(central_row.dtype),
        "bytes_central_row": central_row.numel() * central_row.element_size(),
        "bytes_central_patch": central_patch.numel() * central_patch.element_size(),
        "shards_merged": shards_loaded,
        "window_bins": window_bins,
        "run_config": run_config or {},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
