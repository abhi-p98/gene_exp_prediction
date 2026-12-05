"""PyTorch datasets for E-S multimodal pretraining."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .hic_patches import accept_patch, extract_hic_patch
from .pairing import load_e0_cell


class PairedEpiMapNPZ(Dataset):
    """Loads smoke / shard npz with keys ``epi`` (N,5000,2) and ``map`` (N,50,50)."""

    def __init__(self, npz_path: Path):
        z = np.load(npz_path)
        self.epi = np.asarray(z["epi"], dtype=np.float32)
        self.map = np.asarray(z["map"], dtype=np.float32)
        if self.epi.ndim != 3 or self.epi.shape[1:] != (5000, 2):
            raise ValueError(f"Bad epi shape {self.epi.shape}")
        if self.map.ndim != 3 or self.map.shape[1:] != (50, 50):
            raise ValueError(f"Bad map shape {self.map.shape}")
        if len(self.epi) != len(self.map):
            raise ValueError("epi/map length mismatch")

    def __len__(self) -> int:
        return len(self.epi)

    def __getitem__(self, idx: int):
        epi = torch.from_numpy(self.epi[idx])
        amap = torch.from_numpy(self.map[idx]).unsqueeze(0)
        return amap, epi


class ManifestPairDataset(Dataset):
    """On-the-fly E0 + Hi-C pairs from a role index CSV (pre-filtered chrom roles).

    Rows that fail Hi-C QC are replaced by a fallback accepted index (deterministic)
    so DataLoader length stays fixed; QC stats should be measured separately.
    Keeps at most one cell's epi tensor resident to limit RAM.
    """

    def __init__(self, index_csv: Path):
        self.index = pd.read_csv(index_csv)
        required = {"cell", "row_index", "chrom", "tss_bin"}
        if not required.issubset(self.index.columns):
            raise ValueError(f"{index_csv} missing {required - set(self.index.columns)}")
        # Sort by cell then chrom for CSR locality during sequential scans
        self.index = self.index.sort_values(["cell", "chrom"]).reset_index(drop=True)
        self._epi_cell: str | None = None
        self._epi = None
        self._fallback = None
        # Probe first accepted pair for fallback
        for i in range(min(len(self.index), 2000)):
            item = self._try_item(i)
            if item is not None:
                self._fallback = item
                break
        if self._fallback is None:
            raise RuntimeError(f"No accepted Hi-C pairs in {index_csv}")

    def __len__(self) -> int:
        return len(self.index)

    def _epi_row(self, cell: str, row_index: int) -> np.ndarray:
        if self._epi_cell != cell:
            _, epi, _ = load_e0_cell(cell)
            self._epi = epi
            self._epi_cell = cell
        return np.array(self._epi[row_index], dtype=np.float32, copy=True)

    def _try_item(self, idx: int):
        r = self.index.iloc[idx]
        cell = str(r["cell"])
        chrom = str(r["chrom"])
        try:
            mat, _ = extract_hic_patch(cell, chrom, int(r["tss_bin"]))
        except Exception:  # noqa: BLE001
            return None
        if not accept_patch(mat):
            return None
        epi = self._epi_row(cell, int(r["row_index"]))
        amap = torch.from_numpy(np.asarray(mat, dtype=np.float32)).unsqueeze(0)
        return amap, torch.from_numpy(epi)

    def __getitem__(self, idx: int):
        item = self._try_item(idx)
        if item is None:
            return self._fallback
        return item
