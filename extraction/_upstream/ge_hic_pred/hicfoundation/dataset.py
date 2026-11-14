"""PyTorch Dataset / DataLoader for HiCFoundation bulk extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ge_hic_pred.hicfoundation.preprocess import format_model_input
from ge_hic_pred.hicfoundation.sparse_cache import ChromosomeSparseCache, MAX_WINDOW_BINS


@dataclass
class LocusBatchItem:
    locus_id: str
    chrom: str
    bin5: int
    tensor: torch.Tensor | None
    meta: dict[str, Any]


class ChromosomeLocusDataset(Dataset):
    """Yield preprocessed model inputs for all loci on one chromosome (sparse cache only)."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        cache: ChromosomeSparseCache,
        chrom: str,
        window_bins: int,
        source_bins: int | None = None,
    ):
        self.cache = cache
        self.window_bins = window_bins
        self.source_bins = source_bins or window_bins
        sub = manifest[manifest["chr"] == chrom].copy()
        self.rows = sub.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> LocusBatchItem:
        row = self.rows.iloc[idx]
        mat, bounds = self.cache.extract_window(
            row["chr"], int(row["bin5"]), self.window_bins, source_bins=self.source_bins
        )
        meta = bounds.to_dict()
        window_sum = float(mat.sum())
        meta["window_sum_counts"] = window_sum
        meta["empty_window"] = window_sum == 0.0
        if meta["empty_window"]:
            meta["embedding_status"] = "empty_window_no_encoder"
            meta["fallback_reason"] = "no_contacts_in_sparse_window"
        tensor = format_model_input(mat) if not meta["empty_window"] else None
        return LocusBatchItem(
            locus_id=row["locus_id"],
            chrom=row["chr"],
            bin5=int(row["bin5"]),
            tensor=tensor,
            meta=meta,
        )


def collate_locus_batch(items: list[LocusBatchItem]) -> dict[str, Any]:
    nonempty = [x for x in items if x.tensor is not None]
    empty = [x for x in items if x.tensor is None]
    batch: dict[str, Any] = {
        "locus_id": [x.locus_id for x in items],
        "chrom": [x.chrom for x in items],
        "bin5": torch.tensor([x.bin5 for x in items], dtype=torch.int64),
        "meta": [x.meta for x in items],
        "empty_indices": [i for i, x in enumerate(items) if x.tensor is None],
    }
    if nonempty:
        batch["input"] = torch.stack([x.tensor for x in nonempty], dim=0)
        batch["nonempty_indices"] = [i for i, x in enumerate(items) if x.tensor is not None]
    else:
        batch["input"] = None
        batch["nonempty_indices"] = []
    return batch


def make_chromosome_dataloader(
    manifest: pd.DataFrame,
    cache: ChromosomeSparseCache,
    chrom: str,
    window_bins: int,
    source_bins: int | None = None,
    batch_size: int = 8,
    num_workers: int = 0,
    pin_memory: bool = True,
    prefetch_factor: int | None = 2,
    persistent_workers: bool | None = None,
) -> DataLoader:
    ds = ChromosomeLocusDataset(manifest, cache, chrom, window_bins, source_bins=source_bins)
    pw = (num_workers > 0) if persistent_workers is None else persistent_workers
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_memory and torch.cuda.is_available(),
        "collate_fn": collate_locus_batch,
        "persistent_workers": pw and num_workers > 0,
    }
    if num_workers > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(ds, **kwargs)


def iter_chromosomes(manifest: pd.DataFrame) -> list[str]:
    return sorted(manifest["chr"].unique().tolist())
