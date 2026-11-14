"""Chromosome split helpers for human hg38 pilot."""

from __future__ import annotations

AUTOSOMES_HG38: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 23))

VAL_CHROMS: frozenset[str] = frozenset({"chr4"})
TEST_CHROMS: frozenset[str] = frozenset({"chr5", "chr11", "chr14"})
TRAIN_CHROMS: frozenset[str] = frozenset(
    c for c in AUTOSOMES_HG38 if c not in VAL_CHROMS and c not in TEST_CHROMS
)


def assign_split(chrom: str) -> str:
    """Return split name for a chromosome."""
    if chrom in VAL_CHROMS:
        return "val"
    if chrom in TEST_CHROMS:
        return "test"
    if chrom in TRAIN_CHROMS:
        return "train"
    return "excluded_non_autosome"
