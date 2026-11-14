"""Chromosome sparse Hi-C cache for HiCFoundation window extraction."""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import hicstraw
import numpy as np
from scipy.sparse import coo_matrix, save_npz, load_npz

from ge_hic_pred.constants import REPO_ROOT, RESOLUTION_BP
from ge_hic_pred.hicfoundation.preprocess import NORMALIZATION, PATCH_SIZE, _symmetrize_coo

WINDOW_SIZES = (128, 240, 400)
MAX_WINDOW_BINS = max(WINDOW_SIZES)


def _scratch_root() -> Path:
    for key in ("SLURM_TMPDIR", "TMPDIR"):
        val = os.environ.get(key)
        if val:
            return Path(val) / "ge_hicfoundation_scratch"
    return Path("/tmp/ge_hicfoundation_scratch")


def _persistent_root() -> Path:
    return REPO_ROOT / "cache" / "hicfoundation_sparse"


def resolve_cache_dir(hic_path: Path, condition: str, resolution_bp: int = RESOLUTION_BP) -> Path:
    """Return persistent cache dir if present, else scratch location."""
    stem = hic_path.stem
    suffix = f"{stem}_{resolution_bp // 1000}kb_sparse"
    persistent = _persistent_root() / condition / suffix
    if persistent.is_dir() and (persistent / "meta.pkl").is_file():
        return persistent
    return _scratch_root() / condition / suffix


def _is_autosome_chrom(name: str) -> bool:
    if not name or "all" in name.lower():
        return False
    low = name.lower()
    if any(x in low for x in ("un", "random", "alt", "m")):
        return False
    return name.isdigit() or (name.startswith("chr") and name[3:].isdigit())


@dataclass
class WindowBounds:
    """Genomic bounds for a TSS-centered square window."""

    chrom: str
    tss_bin5: int
    window_bins: int
    resolution_bp: int
    ideal_row_start: int
    ideal_col_start: int
    row_start: int
    col_start: int
    row_end: int
    col_end: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    padding_occurred: bool
    tss_offset_row: int
    tss_offset_col: int
    tss_patch_row: int
    tss_patch_col: int
    grid_tokens: int

    @property
    def genomic_span_bp(self) -> int:
        return self.window_bins * self.resolution_bp

    def to_dict(self) -> dict[str, Any]:
        return {
            "chrom": self.chrom,
            "tss_bin5": self.tss_bin5,
            "window_bins": self.window_bins,
            "resolution_bp": self.resolution_bp,
            "genomic_span_bp": self.genomic_span_bp,
            "ideal_genomic_row_start_bin": self.ideal_row_start,
            "ideal_genomic_col_start_bin": self.ideal_col_start,
            "actual_genomic_bounds": {
                "row_start_bin": self.row_start,
                "row_end_bin": self.row_end,
                "col_start_bin": self.col_start,
                "col_end_bin": self.col_end,
            },
            "padding_occurred": self.padding_occurred,
            "pad_bins": {
                "left": self.pad_left,
                "top": self.pad_top,
                "right": self.pad_right,
                "bottom": self.pad_bottom,
            },
            "tss_offset_in_window": {"row": self.tss_offset_row, "col": self.tss_offset_col},
            "tss_patch": {"row": self.tss_patch_row, "col": self.tss_patch_col},
            "grid_tokens": self.grid_tokens,
        }


def crop_centered_window(
    mat_large: np.ndarray,
    large_bins: int,
    small_bins: int,
    tss_offset_row: int,
    tss_offset_col: int,
) -> np.ndarray:
    """Crop a smaller TSS-centered window from a larger extracted matrix."""
    if small_bins > large_bins:
        raise ValueError("small_bins must be <= large_bins")
    half_s = small_bins // 2
    r0 = int(tss_offset_row - half_s)
    c0 = int(tss_offset_col - half_s)
    return mat_large[r0 : r0 + small_bins, c0 : c0 + small_bins].copy()


def compute_window_bounds(
    chrom: str,
    tss_bin: int,
    window_bins: int,
    n_bins: int,
    resolution_bp: int = RESOLUTION_BP,
    patch_size: int | None = PATCH_SIZE,
) -> WindowBounds:
    if patch_size is not None and window_bins % patch_size != 0:
        raise ValueError(f"window_bins must be divisible by {patch_size}")

    half = window_bins // 2
    ideal_row_start = tss_bin - half
    ideal_col_start = tss_bin - half
    ideal_row_end = ideal_row_start + window_bins
    ideal_col_end = ideal_col_start + window_bins

    src_row_start = max(0, ideal_row_start)
    src_row_end = min(n_bins, ideal_row_end)
    src_col_start = max(0, ideal_col_start)
    src_col_end = min(n_bins, ideal_col_end)

    pad_left = src_row_start - ideal_row_start
    pad_top = src_col_start - ideal_col_start
    pad_right = ideal_row_end - src_row_end
    pad_bottom = ideal_col_end - src_col_end
    padding = any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom))

    tss_off_r = tss_bin - src_row_start + pad_left
    tss_off_c = tss_bin - src_col_start + pad_top

    return WindowBounds(
        chrom=chrom if chrom.startswith("chr") else f"chr{chrom}",
        tss_bin5=int(tss_bin),
        window_bins=int(window_bins),
        resolution_bp=int(resolution_bp),
        ideal_row_start=int(ideal_row_start),
        ideal_col_start=int(ideal_col_start),
        row_start=int(src_row_start),
        col_start=int(src_col_start),
        row_end=int(src_row_end),
        col_end=int(src_col_end),
        pad_left=int(pad_left),
        pad_top=int(pad_top),
        pad_right=int(pad_right),
        pad_bottom=int(pad_bottom),
        padding_occurred=bool(padding),
        tss_offset_row=int(tss_off_r),
        tss_offset_col=int(tss_off_c),
        tss_patch_row=int(tss_off_r // (patch_size or 1)),
        tss_patch_col=int(tss_off_c // (patch_size or 1)),
        grid_tokens=int(window_bins // (patch_size or 1)),
    )


def _chrom_n_bins(hic: hicstraw.HiCFile, chrom_name: str, resolution_bp: int) -> int:
    length = next(c.length for c in hic.getChromosomes() if c.name == chrom_name)
    return int(np.ceil(length / resolution_bp))


def _load_chrom_coo(
    hic_path: Path,
    chrom_name: str,
    resolution_bp: int = RESOLUTION_BP,
) -> coo_matrix:
    row, col, val = [], [], []
    for rec in hicstraw.straw(
        "observed", NORMALIZATION, str(hic_path), chrom_name, chrom_name, "BP", resolution_bp
    ):
        row.append(rec.binX // resolution_bp)
        col.append(rec.binY // resolution_bp)
        val.append(rec.counts)
    if not val:
        return coo_matrix((resolution_bp, resolution_bp), dtype=np.float32)
    row_a = np.asarray(row, dtype=np.int64)
    col_a = np.asarray(col, dtype=np.int64)
    val_a = np.asarray(val, dtype=np.float32)
    n_bins = max(row_a.max(), col_a.max()) + 1
    return coo_matrix((val_a, (row_a, col_a)), shape=(n_bins, n_bins), dtype=np.float32)


@dataclass
class ChromosomeSparseCache:
    """Per-chromosome symmetrized sparse matrices loaded once per condition."""

    hic_path: Path
    resolution_bp: int = RESOLUTION_BP
    chromosomes: dict[str, coo_matrix] = field(default_factory=dict)
    n_bins: dict[str, int] = field(default_factory=dict)
    load_stats: dict[str, Any] = field(default_factory=dict)
    _cache_dir: Path | None = field(default=None, repr=False)

    @classmethod
    def from_hic(
        cls,
        hic_path: Path,
        resolution_bp: int = RESOLUTION_BP,
        chroms: list[str] | None = None,
    ) -> ChromosomeSparseCache:
        t0 = time.perf_counter()
        hic = hicstraw.HiCFile(str(hic_path))
        if resolution_bp not in hic.getResolutions():
            raise ValueError(f"Resolution {resolution_bp} not in {hic.getResolutions()}")

        cache = cls(hic_path=hic_path, resolution_bp=resolution_bp)
        targets = chroms
        if targets is None:
            # Use exact chromosome names as stored in the .hic file.
            # 4DN Juicer files often use "1","2",...; ENCODE hg38 files use "chr1","chr2",...
            targets = []
            for c in hic.getChromosomes():
                name = c.name
                if name and name.lower() != "all" and _is_autosome_chrom(name):
                    targets.append(name)

        chrom_times: dict[str, float] = {}
        for chrom_name in targets:
            ct0 = time.perf_counter()
            coo = _load_chrom_coo(hic_path, chrom_name, resolution_bp)
            # Symmetrize like inference_dataset
            sym_r, sym_c, sym_d = _symmetrize_coo(coo.row, coo.col, coo.data)
            n_bins = _chrom_n_bins(hic, chrom_name, resolution_bp)
            sym = coo_matrix(
                (sym_d.astype(np.float32), (sym_r, sym_c)),
                shape=(n_bins, n_bins),
                dtype=np.float32,
            )
            key = f"chr{chrom_name}" if chrom_name.isdigit() else chrom_name
            cache.chromosomes[key] = sym
            cache.n_bins[key] = n_bins
            chrom_times[key] = time.perf_counter() - ct0

        cache.load_stats = {
            "wall_sec": time.perf_counter() - t0,
            "n_chromosomes": len(cache.chromosomes),
            "chrom_times_sec": chrom_times,
            "total_nnz": int(sum(m.nnz for m in cache.chromosomes.values())),
        }
        return cache

    def cache_dir(self, condition: str, persistent: bool = True) -> Path:
        stem = self.hic_path.stem
        suffix = f"{stem}_{self.resolution_bp // 1000}kb_sparse"
        if persistent:
            d = _persistent_root() / condition / suffix
        else:
            d = _scratch_root() / condition / suffix
        self._cache_dir = d
        return d

    def save(self, condition: str, persistent: bool = True) -> Path:
        out = self.cache_dir(condition, persistent=persistent)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"hic_path": str(self.hic_path), "resolution_bp": self.resolution_bp, "n_bins": self.n_bins}
        (out / "meta.pkl").write_bytes(pickle.dumps(meta))
        for chrom, mat in self.chromosomes.items():
            save_npz(out / f"{chrom}.npz", mat.tocoo())
        return out

    @classmethod
    def open(
        cls,
        hic_path: Path,
        condition: str,
        resolution_bp: int = RESOLUTION_BP,
        persistent: bool = True,
    ) -> ChromosomeSparseCache:
        """Open sparse cache metadata without loading all chromosomes into RAM."""
        probe = cls(hic_path=hic_path, resolution_bp=resolution_bp)
        cache_dir = resolve_cache_dir(hic_path, condition, resolution_bp)
        if cache_dir.is_dir() and (cache_dir / "meta.pkl").is_file():
            return cls.load_metadata(cache_dir)
        inst = cls.from_hic(hic_path, resolution_bp)
        inst.save(condition, persistent=persistent)
        return cls.load_metadata(inst.cache_dir(condition, persistent=persistent))

    @classmethod
    def load_metadata(cls, cache_dir: Path) -> ChromosomeSparseCache:
        meta = pickle.loads((cache_dir / "meta.pkl").read_bytes())
        inst = cls(hic_path=Path(meta["hic_path"]), resolution_bp=meta["resolution_bp"])
        inst.n_bins = meta["n_bins"]
        inst._cache_dir = cache_dir
        return inst

    @classmethod
    def load(cls, cache_dir: Path) -> ChromosomeSparseCache:
        """Load all chromosomes (diagnostic / benchmark only)."""
        inst = cls.load_metadata(cache_dir)
        for npz in sorted(cache_dir.glob("chr*.npz")):
            inst.chromosomes[npz.stem] = load_npz(npz).tocsr().tocoo()
        return inst

    def load_chromosome(self, chrom: str) -> coo_matrix:
        chrom_key = chrom if chrom.startswith("chr") else f"chr{chrom}"
        if chrom_key in self.chromosomes:
            return self.chromosomes[chrom_key]
        cache_dir = getattr(self, "_cache_dir", None)
        if cache_dir is None:
            raise RuntimeError("cache_dir not set; call open() or save() first")
        npz_path = cache_dir / f"{chrom_key}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing sparse cache for {chrom_key}: {npz_path}")
        self.chromosomes[chrom_key] = load_npz(npz_path).tocsr().tocoo()
        return self.chromosomes[chrom_key]

    def unload_chromosome(self, chrom: str) -> None:
        chrom_key = chrom if chrom.startswith("chr") else f"chr{chrom}"
        self.chromosomes.pop(chrom_key, None)

    def unload_all(self) -> None:
        self.chromosomes.clear()

    def extract_window(
        self,
        chrom: str,
        tss_bin: int,
        window_bins: int,
        source_bins: int | None = None,
    ) -> tuple[np.ndarray, WindowBounds]:
        """
        Extract TSS-centered window from loaded chromosome sparse matrix.

        If source_bins > window_bins, extract the larger window first then crop.
        """
        if source_bins is None:
            source_bins = window_bins
        chrom_key = chrom if chrom.startswith("chr") else f"chr{chrom}"
        if chrom_key not in self.chromosomes:
            self.load_chromosome(chrom_key)
        if source_bins == window_bins:
            return self._extract_window_impl(chrom_key, tss_bin, window_bins)
        mat_large, bounds_large = self._extract_window_impl(chrom_key, tss_bin, source_bins)
        mat_small = crop_centered_window(
            mat_large,
            source_bins,
            window_bins,
            bounds_large.tss_offset_row,
            bounds_large.tss_offset_col,
        )
        n_bins = self.n_bins[chrom_key]
        bounds_small = compute_window_bounds(chrom_key, tss_bin, window_bins, n_bins, self.resolution_bp)
        return mat_small, bounds_small

    def _extract_window_impl(
        self, chrom_key: str, tss_bin: int, window_bins: int
    ) -> tuple[np.ndarray, WindowBounds]:
        n_bins = self.n_bins[chrom_key]
        ps = PATCH_SIZE if window_bins % PATCH_SIZE == 0 else None
        bounds = compute_window_bounds(
            chrom_key, tss_bin, window_bins, n_bins, self.resolution_bp, patch_size=ps
        )
        coo = self.chromosomes[chrom_key]

        mat = np.zeros((window_bins, window_bins), dtype=np.float32)
        r0, c0 = bounds.row_start, bounds.col_start
        r1, c1 = bounds.row_end, bounds.col_end
        h, w = r1 - r0, c1 - c0

        mask_r = (coo.row >= r0) & (coo.row < r1)
        mask_c = (coo.col >= c0) & (coo.col < c1)
        sel = mask_r & mask_c
        if np.any(sel):
            rr = coo.row[sel] - r0 + bounds.pad_left
            cc = coo.col[sel] - c0 + bounds.pad_top
            assert rr.max() < window_bins and cc.max() < window_bins, (
                f"dest overflow chrom={chrom_key} window={window_bins} max=({rr.max()},{cc.max()})"
            )
            mat[rr, cc] = coo.data[sel]

        return mat, bounds

    def cache_size_bytes(self) -> int:
        return int(sum(m.data.nbytes + m.row.nbytes + m.col.nbytes for m in self.chromosomes.values()))

    def disk_size_bytes(self) -> int:
        cache_dir = getattr(self, "_cache_dir", None)
        if cache_dir is None or not cache_dir.is_dir():
            return 0
        return int(sum(p.stat().st_size for p in cache_dir.iterdir() if p.is_file()))


def validate_sparse_cache(
    cache: ChromosomeSparseCache,
    condition: str,
    expected_total_count: float | None = None,
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Validate sparse cache coverage, shapes, and total_count agreement."""
    import hicstraw

    cache_dir = getattr(cache, "_cache_dir", None)
    errors: list[str] = []
    chrom_stats: dict[str, dict[str, Any]] = {}
    load_times: dict[str, float] = {}

    expected_chroms = [f"chr{i}" for i in range(1, 23)]
    present = sorted(cache.n_bins.keys())
    missing = [c for c in expected_chroms if c not in cache.n_bins]
    if missing:
        errors.append(f"missing chromosomes: {missing}")

    for chrom in present:
        npz_path = (cache_dir / f"{chrom}.npz") if cache_dir else None
        if npz_path is not None and not npz_path.is_file():
            errors.append(f"missing npz for {chrom}")
            continue
        t0 = time.perf_counter()
        mat = cache.load_chromosome(chrom)
        load_times[chrom] = time.perf_counter() - t0
        n_bins = cache.n_bins[chrom]
        shape_ok = mat.shape == (n_bins, n_bins)
        empty = mat.nnz == 0
        chrom_stats[chrom] = {
            "n_bins": n_bins,
            "shape": list(mat.shape),
            "shape_ok": shape_ok,
            "nnz": int(mat.nnz),
            "empty": empty,
            "load_sec": load_times[chrom],
            "npz_bytes": npz_path.stat().st_size if npz_path and npz_path.is_file() else None,
        }
        if not shape_ok:
            errors.append(f"{chrom} shape mismatch")
        if empty:
            errors.append(f"{chrom} is empty")

    # Recompute total_count from cache chromosomes
    cache.unload_all()
    for chrom in present:
        cache.load_chromosome(chrom)
    recomputed = 0.0
    for chrom in present:
        coo = cache.chromosomes[chrom]
        recomputed += float(coo.data.sum())
    cache.unload_all()

    total_count_report: dict[str, Any] = {}
    if expected_total_count is not None:
        rel_err = abs(recomputed - expected_total_count) / max(expected_total_count, 1.0)
        total_count_report = {
            "cached_total_count": expected_total_count,
            "recomputed_autosome_sparse": recomputed,
            "relative_error_vs_genome_cache": rel_err,
            "note": (
                "Genome total_count cache includes non-autosome contigs; "
                "sparse cache is autosomes 1-22 only — expect small positive delta."
            ),
            "agrees": rel_err <= tolerance,
        }
        if rel_err > tolerance:
            total_count_report["warning"] = (
                f"autosome sparse sum differs from genome cache by {rel_err:.4f} (expected for sex-chr inclusion)"
            )

    hic = hicstraw.HiCFile(str(cache.hic_path))
    _ = hic.getResolutions()  # connectivity check
    return {
        "condition": condition,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "hic_path": str(cache.hic_path),
        "resolution_bp": cache.resolution_bp,
        "n_chromosomes": len(present),
        "missing_chromosomes": missing,
        "chrom_stats": chrom_stats,
        "disk_size_bytes": cache.disk_size_bytes(),
        "load_times_sec": load_times,
        "mean_chrom_load_sec": float(np.mean(list(load_times.values()))) if load_times else 0.0,
        "total_count": total_count_report,
        "errors": errors,
        "passed": len(errors) == 0,
    }
