"""Process-level fold cache for final=True loads.

Separate from hpo3_per_fold validation-only cache. Keyed by (experiment, fold, final).
"""

from __future__ import annotations

from typing import Any

_CACHE: dict[tuple[str, str, bool], tuple[Any, dict]] = {}
_STATS = {"hits": 0, "misses": 0, "loads": 0}


def cache_stats() -> dict[str, int]:
    return dict(_STATS)


def get_fold_arrays(experiment: str, fold: str, *, final: bool = True):
    from framework import load_fold, scaled_arrays

    key = (experiment, fold, bool(final))
    if key in _CACHE:
        _STATS["hits"] += 1
        return _CACHE[key]
    _STATS["misses"] += 1
    _STATS["loads"] += 1
    fd = load_fold(experiment, fold, final=final)
    arrays = scaled_arrays(fd)
    # Protect arrays against accidental in-place mutation across seeds.
    for name, arr in arrays.items():
        arr.setflags(write=False)
        arrays[name] = arr
    _CACHE[key] = (fd, arrays)
    return fd, arrays
