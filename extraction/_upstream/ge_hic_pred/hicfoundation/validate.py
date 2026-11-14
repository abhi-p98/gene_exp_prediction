"""Validation for HiCFoundation production embedding caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ge_hic_pred.constants import REPO_ROOT
from ge_hic_pred.hicfoundation.checkpoint import DEFAULT_CHECKPOINT, MANIFEST_PATH, sha256_file


def _checkpoint_hash() -> str | None:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text()).get("sha256")
    if DEFAULT_CHECKPOINT.is_file():
        return sha256_file(DEFAULT_CHECKPOINT)
    return None


def validate_hicfoundation_cache(
    out_dir: Path,
    manifest: pd.DataFrame | None = None,
    window_bins: int = 240,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Validate consolidated HiCFoundation cache at out_dir.

    Does not require GPU. Checks shapes, dtypes, NaN/Inf, ordering, metadata.
    """
    grid_tokens = window_bins // 16
    errors: list[str] = []
    warnings: list[str] = []

    required = ["meta.json", "locus_ids.json", "bounds.json", "central_row.pt", "central_patch.pt"]
    for name in required:
        if not (out_dir / name).is_file():
            errors.append(f"missing {name}")

    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    meta = json.loads((out_dir / "meta.json").read_text())
    locus_ids: list[str] = json.loads((out_dir / "locus_ids.json").read_text())
    bounds: list[dict] = json.loads((out_dir / "bounds.json").read_text())
    central_row = torch.load(out_dir / "central_row.pt", map_location="cpu", weights_only=False)
    central_patch = torch.load(out_dir / "central_patch.pt", map_location="cpu", weights_only=False)

    n = len(locus_ids)
    checks: dict[str, Any] = {
        "n_loci": n,
        "n_unique_locus_ids": len(set(locus_ids)),
        "duplicate_locus_ids": n - len(set(locus_ids)),
        "central_row_shape": list(central_row.shape),
        "central_patch_shape": list(central_patch.shape),
        "expected_row_shape": [n, grid_tokens, 1024],
        "expected_patch_shape": [n, 1024],
        "dtype": str(central_row.dtype),
        "has_nan": bool(torch.isnan(central_row).any() or torch.isnan(central_patch).any()),
        "has_inf": bool(torch.isinf(central_row).any() or torch.isinf(central_patch).any()),
        "n_bounds": len(bounds),
    }

    empty_window_count = sum(
        1 for b in bounds if b.get("empty_window") or b.get("embedding_status") == "empty_window_no_encoder"
    )
    fp32_fallback_count = sum(1 for b in bounds if b.get("inference_dtype") == "fp32_fallback")
    checks["n_empty_window_fallback"] = empty_window_count
    checks["n_fp32_fallback"] = fp32_fallback_count
    checks["n_nan_loci"] = int(
        (torch.isnan(central_row).any(dim=(1, 2)) | torch.isnan(central_patch).any(dim=1)).sum()
    )
    checks["has_nan"] = checks["n_nan_loci"] > 0
    checks["has_inf"] = bool(torch.isinf(central_row).any() or torch.isinf(central_patch).any())

    if checks["duplicate_locus_ids"] > 0:
        errors.append("duplicate locus_ids")
    if list(central_row.shape) != checks["expected_row_shape"]:
        errors.append(f"central_row shape mismatch: {list(central_row.shape)}")
    if list(central_patch.shape) != checks["expected_patch_shape"]:
        errors.append(f"central_patch shape mismatch: {list(central_patch.shape)}")
    if checks["has_inf"]:
        errors.append("Inf in tensors")
    for i in range(n):
        row_nan = bool(torch.isnan(central_row[i]).any()) or bool(torch.isnan(central_patch[i]).any())
        if not row_nan:
            continue
        b = bounds[i]
        if not (b.get("empty_window") or b.get("embedding_status") == "empty_window_no_encoder"):
            errors.append(f"NaN at locus {locus_ids[i]} without empty_window metadata")
            break
    if len(bounds) != n:
        errors.append(f"bounds count {len(bounds)} != n_loci {n}")

    padding_count = sum(1 for b in bounds if b.get("padding_occurred"))
    tss_center_count = sum(
        1
        for b in bounds
        if b.get("tss_patch", {}).get("row") == grid_tokens // 2
        and b.get("tss_patch", {}).get("col") == grid_tokens // 2
    )
    checks["n_padding_loci"] = padding_count
    checks["tss_patch_center_count"] = tss_center_count

    if manifest is not None:
        exp_ids = manifest["locus_id"].tolist()
        checks["ordering_matches_manifest"] = locus_ids == exp_ids
        if not checks["ordering_matches_manifest"]:
            errors.append("locus_ids order does not match manifest")
        # chr/bin/TSS consistency via bounds + manifest
        mdf = manifest.set_index("locus_id")
        chr_bin_errors = 0
        for i, lid in enumerate(locus_ids):
            if lid not in mdf.index:
                chr_bin_errors += 1
                continue
            row = mdf.loc[lid]
            b = bounds[i]
            if b.get("chrom") != row["chr"] or int(b.get("tss_bin5", -1)) != int(row["bin5"]):
                chr_bin_errors += 1
        checks["chr_bin5_metadata_errors"] = chr_bin_errors
        if chr_bin_errors:
            errors.append(f"{chr_bin_errors} chr/bin5 metadata mismatches")

    ckpt_hash = _checkpoint_hash()
    checks["checkpoint_sha256"] = ckpt_hash
    if expected_config:
        run_cfg = meta.get("run_config") or {}
        for k, v in expected_config.items():
            if run_cfg.get(k) != v and meta.get(k) != v:
                warnings.append(f"config key {k}: expected {v}, got {run_cfg.get(k, meta.get(k))}")
        if ckpt_hash and expected_config.get("checkpoint_sha256"):
            if ckpt_hash != expected_config["checkpoint_sha256"]:
                errors.append("checkpoint hash mismatch")

    checks["bytes_total"] = meta.get("bytes_central_row", 0) + meta.get("bytes_central_patch", 0)
    checks["passed"] = len(errors) == 0

    report = {
        "cache_dir": str(out_dir),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "passed": checks["passed"],
    }
    (out_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
