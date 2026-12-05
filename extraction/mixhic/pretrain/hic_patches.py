"""Extract MIX-HIC-style (50,50) Hi-C patches for gene TSS bins.

Preferred: KR CSR caches under ``extraction.mixhic.sparse_hic_root`` /
``work_dir/mixhic/sparse_hic/{CELL}/*_5kb_observed_KR``.
Fallback: hicstraw from ``extraction.hicfoundation.hic_files`` in paths.yaml.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import load_npz

from extraction.mixhic.protocol import (
    MIN_HIC_NONZERO_FRAC,
    RESOLUTION_BP,
    WIDTH_BINS,
    hic_file_map,
    sparse_hic_root,
)


def find_csr_dir(cell: str) -> Path | None:
    root = sparse_hic_root() / cell
    if not root.is_dir():
        return None
    cands = sorted(root.glob("*_5kb_observed_KR"))
    return cands[0] if cands else None


@lru_cache(maxsize=3)
def _load_csr(cell: str, chrom: str):
    d = find_csr_dir(cell)
    if d is None:
        raise FileNotFoundError(f"No KR CSR cache for {cell}")
    path = d / f"{chrom}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    return load_npz(path)


def extract_patch_csr(cell: str, chrom: str, tss_bin: int, width: int = WIDTH_BINS) -> tuple[np.ndarray, dict[str, Any]]:
    m = _load_csr(cell, chrom)
    a, b = tss_bin - width, tss_bin + width
    if a < 0 or b > m.shape[0] or b > m.shape[1]:
        raise IndexError(f"TSS window out of range: {chrom} bin={tss_bin} shape={m.shape}")
    win = m[a:b, a:b].toarray().astype(np.float32)
    if win.shape != (2 * width, 2 * width):
        raise RuntimeError(f"Expected {(2 * width, 2 * width)}, got {win.shape}")
    meta = {
        "source": "sparse_hic_KR_csr",
        "csr_dir": str(find_csr_dir(cell)),
        "normalization": "observed_KR",
        "resolution_bp": RESOLUTION_BP,
    }
    return win, meta


def extract_patch_hicstraw(
    cell: str,
    chrom: str,
    tss_bin: int,
    width: int = WIDTH_BINS,
    norm: str = "SCALE",
) -> tuple[np.ndarray, dict[str, Any]]:
    import hicstraw

    hic_map = hic_file_map()
    if cell not in hic_map or not hic_map[cell].is_file():
        raise FileNotFoundError(
            f"No .hic for {cell} in extraction.hicfoundation.hic_files (and no KR CSR cache)"
        )
    hic_path = hic_map[cell]
    hic = hicstraw.HiCFile(str(hic_path))
    chroms = {c.name for c in hic.getChromosomes()}
    key = chrom if chrom in chroms else chrom.replace("chr", "")
    if key not in chroms and f"chr{key}" in chroms:
        key = f"chr{key}"
    start = (tss_bin - width) * RESOLUTION_BP
    end_incl = (tss_bin + width) * RESOLUTION_BP - 1
    mzd = hic.getMatrixZoomData(key, key, "observed", norm, "BP", RESOLUTION_BP)
    mat = np.asarray(
        mzd.getRecordsAsMatrix(int(start), int(end_incl), int(start), int(end_incl)),
        dtype=np.float32,
    )
    target = 2 * width
    if mat.shape[0] != target or mat.shape[1] != target:
        if mat.shape[0] >= target and mat.shape[1] >= target:
            mat = mat[:target, :target]
        else:
            raise RuntimeError(f"Bad Hi-C shape {mat.shape} for {cell} {chrom} {tss_bin}")
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    meta = {
        "source": "hicstraw_fallback",
        "hic_path": str(hic_path),
        "normalization": f"observed_{norm}",
        "resolution_bp": RESOLUTION_BP,
        "note": "Used when KR CSR cache absent. Prefer CSR for paper-matched mouse runs.",
    }
    return mat, meta


def extract_hic_patch(cell: str, chrom: str, tss_bin: int) -> tuple[np.ndarray, dict[str, Any]]:
    if find_csr_dir(cell) is not None:
        return extract_patch_csr(cell, chrom, tss_bin)
    return extract_patch_hicstraw(cell, chrom, tss_bin)


def accept_patch(mat: np.ndarray, min_nonzero_frac: float = MIN_HIC_NONZERO_FRAC) -> bool:
    if mat.shape != (50, 50):
        return False
    if not np.isfinite(mat).all():
        return False
    return (np.count_nonzero(mat) / mat.size) >= min_nonzero_frac
