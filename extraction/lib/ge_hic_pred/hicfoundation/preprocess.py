"""Hi-C window extraction and HiCFoundation input formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ge_hic_pred.constants import REPO_ROOT, RESOLUTION_BP, load_config, repo_path

try:
    from extraction.config import foundation_tools_root

    HICF_ROOT = foundation_tools_root() / "HiCFoundation"
except Exception:
    HICF_ROOT = REPO_ROOT / "foundation_tools" / "HiCFoundation"
PATCH_SIZE = 16
NORMALIZATION = "NONE"
TOTAL_COUNT_CACHE = REPO_ROOT / "diagnostics" / "hicfoundation" / "total_count_cache.json"


def _hicf_import():
    if "torch._six" not in sys.modules:
        import collections.abc
        import types

        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        sys.modules["torch._six"] = six
    if str(HICF_ROOT) not in sys.path:
        sys.path.insert(0, str(HICF_ROOT))


def condition_hic_path(condition: str) -> Path:
    cfg = load_config()
    for cond in cfg["conditions"]:
        if cond["id"] == condition:
            matches = sorted(repo_path(cond["hic_glob"]).parent.glob("*.hic"))
            if not matches:
                raise FileNotFoundError(f"No .hic for condition {condition}")
            return matches[0]
    raise KeyError(f"Unknown condition: {condition}")


def resolve_locus(
    gene_id: str | None = None,
    chrom: str | None = None,
    tss: int | None = None,
    gene_index_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve gene_id or chr/tss to canonical locus metadata from gene index."""
    gi_path = gene_index_path or repo_path("indices/human/gene_index.parquet")
    gi = pd.read_parquet(gi_path)

    if gene_id is not None:
        rows = gi[gi["gene_id"].str.startswith(gene_id.split(".")[0])]
        if rows.empty:
            raise ValueError(f"gene_id not found: {gene_id}")
        row = rows.drop_duplicates("gene_id").iloc[0]
    elif chrom is not None and tss is not None:
        chrom = chrom if chrom.startswith("chr") else f"chr{chrom}"
        rows = gi[(gi["chr"] == chrom) & (gi["tss"] == int(tss))]
        if rows.empty:
            raise ValueError(f"No gene at {chrom}:{tss}")
        row = rows.iloc[0]
    else:
        raise ValueError("Provide gene_id or (chrom, tss)")

    return {
        "gene_id": row["gene_id"],
        "chr": row["chr"],
        "tss": int(row["tss"]),
        "bin5": int(row["bin5"]),
        "resolution_bp": RESOLUTION_BP,
    }


def _symmetrize_coo(row: np.ndarray, col: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match HiCFoundation inference_dataset symmetrization."""
    combine_row = np.concatenate([row, col])
    combine_col = np.concatenate([col, row])
    combine_data = np.concatenate([data, data]).astype(np.float64)
    diag = combine_row == combine_col
    combine_data[diag] = combine_data[diag] / 2.0
    return combine_row, combine_col, combine_data


def compute_genome_total_count(hic_path: Path, resolution_bp: int = RESOLUTION_BP) -> float:
    """
    Genome-wide observed contact sum (NONE norm), symmetrized per chromosome.

    Mirrors HiCFoundation inference_dataset total_count accumulation.
    """
    import hicstraw

    hic = hicstraw.HiCFile(str(hic_path))
    if resolution_bp not in hic.getResolutions():
        raise ValueError(f"Resolution {resolution_bp} not in .hic: {hic.getResolutions()}")

    total = 0.0
    chroms = [c for c in hic.getChromosomes() if c.name and "all" not in c.name.lower()]
    for chrom in chroms:
        name = chrom.name
        if any(x in name.lower() for x in ("un", "random", "alt", "m")):
            continue
        records = hicstraw.straw(
            "observed", NORMALIZATION, str(hic_path), name, name, "BP", resolution_bp
        )
        row, col, val = [], [], []
        for rec in records:
            row.append(rec.binX // resolution_bp)
            col.append(rec.binY // resolution_bp)
            val.append(rec.counts)
        if not val:
            continue
        row_a = np.asarray(row, dtype=np.int64)
        col_a = np.asarray(col, dtype=np.int64)
        val_a = np.asarray(val, dtype=np.float64)
        _, _, sym_data = _symmetrize_coo(row_a, col_a, val_a)
        total += float(sym_data.sum())
    return total


def load_total_count_cache(condition: str) -> float | None:
    if not TOTAL_COUNT_CACHE.is_file():
        return None
    cache = json.loads(TOTAL_COUNT_CACHE.read_text())
    entry = cache.get(condition)
    if entry is None:
        return None
    return float(entry["total_count"])


def save_total_count_cache(condition: str, hic_path: Path, total_count: float) -> None:
    cache: dict[str, Any] = {}
    if TOTAL_COUNT_CACHE.is_file():
        cache = json.loads(TOTAL_COUNT_CACHE.read_text())
    cache[condition] = {
        "total_count": total_count,
        "log10_total_count": float(np.log10(total_count)),
        "hic_path": str(hic_path),
        "normalization": NORMALIZATION,
        "resolution_bp": RESOLUTION_BP,
    }
    TOTAL_COUNT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    TOTAL_COUNT_CACHE.write_text(json.dumps(cache, indent=2) + "\n")


def extract_tss_window(
    hic_path: Path,
    chrom: str,
    tss_bin: int,
    window_bins: int = 240,
    resolution_bp: int = RESOLUTION_BP,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    DIAGNOSTIC / FALLBACK ONLY — scans full chromosome via hicstraw per call.

    Production extraction must use ChromosomeSparseCache.extract_window().
    """
    import hicstraw

    if window_bins % PATCH_SIZE != 0:
        raise ValueError(f"window_bins must be divisible by {PATCH_SIZE}")

    chrom_name = chrom.replace("chr", "")
    half = window_bins // 2
    # Ideal genomic center: TSS bin
    ideal_row_start = tss_bin - half
    ideal_col_start = tss_bin - half

    # Actual extraction bounds (may clip at chromosome start)
    row_start = max(0, ideal_row_start)
    col_start = max(0, ideal_col_start)
    row_end = row_start + window_bins
    col_end = col_start + window_bins

    # Chromosome extent in bins
    hic = hicstraw.HiCFile(str(hic_path))
    chrom_len_bp = next(c.length for c in hic.getChromosomes() if c.name == chrom_name)
    n_bins = int(np.ceil(chrom_len_bp / resolution_bp))
    row_end = min(row_end, n_bins)
    col_end = min(col_end, n_bins)

    # Fetch observed contacts (NONE normalization)
    mat = np.zeros((window_bins, window_bins), dtype=np.float32)
    records = hicstraw.straw(
        "observed", NORMALIZATION, str(hic_path), chrom_name, chrom_name, "BP", resolution_bp
    )
    for rec in records:
        bx, by = rec.binX // resolution_bp, rec.binY // resolution_bp
        if row_start <= bx < row_end and col_start <= by < col_end:
            mat[bx - row_start, by - col_start] = rec.counts

    # Symmetrize extracted submatrix
    mat = mat + mat.T - np.diag(np.diag(mat))

    tss_offset_row = tss_bin - row_start
    tss_offset_col = tss_bin - col_start
    tss_patch_row = tss_offset_row // PATCH_SIZE
    tss_patch_col = tss_offset_col // PATCH_SIZE

    pad_left = max(0, -ideal_row_start)
    pad_top = max(0, -ideal_col_start)
    padding_occurred = pad_left > 0 or pad_top > 0 or row_end - row_start < window_bins

    meta: dict[str, Any] = {
        "chrom": chrom if chrom.startswith("chr") else f"chr{chrom}",
        "tss_bin5": int(tss_bin),
        "window_bins": int(window_bins),
        "resolution_bp": int(resolution_bp),
        "normalization": NORMALIZATION,
        "ideal_genomic_row_start_bin": int(ideal_row_start),
        "ideal_genomic_col_start_bin": int(ideal_col_start),
        "actual_matrix_row_start_bin": int(row_start),
        "actual_matrix_col_start_bin": int(col_start),
        "actual_matrix_row_end_bin": int(row_end),
        "actual_matrix_col_end_bin": int(col_end),
        "requested_genomic_bounds": {
            "row_start_bin": int(ideal_row_start),
            "row_end_bin": int(ideal_row_start + window_bins),
            "col_start_bin": int(ideal_col_start),
            "col_end_bin": int(ideal_col_start + window_bins),
        },
        "actual_genomic_bounds": {
            "row_start_bin": int(row_start),
            "row_end_bin": int(row_end),
            "col_start_bin": int(col_start),
            "col_end_bin": int(col_end),
        },
        "padding_occurred": bool(padding_occurred),
        "pad_bins_left": int(pad_left),
        "pad_bins_top": int(pad_top),
        "tss_offset_in_window": {"row": int(tss_offset_row), "col": int(tss_offset_col)},
        "tss_patch": {"row": int(tss_patch_row), "col": int(tss_patch_col)},
        "nonzero_fraction": float(np.count_nonzero(mat) / mat.size),
        "window_sum_counts": float(mat.sum()),
    }
    return mat, meta


def format_model_input(mat: np.ndarray) -> torch.Tensor:
    """Native HiCFoundation preprocessing: log10(x+1) -> RGB -> ImageNet norm."""
    _hicf_import()
    from inference.load_model import format_input

    t = torch.from_numpy(mat).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    return format_input(t)
