"""H_row15 scaling used by the original gates (from original_gates_v1/framework.py)."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

import ge_gates.data.store as store
from ge_gates.models.registry import DIMS


def scaled_arrays(fd) -> dict[str, np.ndarray]:
    """Return standardized C, H, E arrays for one fold.

    H uses the original_row15 protocol: fit StandardScaler on all 15 TSS-row tokens
    of source training rows, then transform the center token (index 7). Cross-species
    folds fit on the source-species store rows only.
    """
    arrays = {"C": fd.scaled("C"), "E": fd.scaled("E")}
    if fd.cross_species:
        rows = store.load(fd.exp["species_train"], need=("H_row",))["H_row"]
        if not np.all(fd.meta.iloc[fd.tr].species == fd.exp["species_train"]):
            raise RuntimeError("H scaler includes target rows")
        scaler = StandardScaler().fit(np.asarray(rows[fd.tr], np.float32).reshape(-1, 1024))
        h = scaler.transform(np.asarray(fd._store["H_center"], np.float32)).astype(np.float32)
        fd.scaler_stats["H_row15"] = {
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "n_fit_rows": np.asarray(len(fd.tr)),
        }
    else:
        fd._store["H_row"] = store.load(fd.species, need=("H_row",))["H_row"]
        h = fd.scaled("H_row15")
    arrays["H"] = h
    if len(fd.sealed_rows):
        arrays["H"][fd.sealed_rows] = np.nan
    if not all(a.shape == (len(fd.meta), DIMS[k]) for k, a in arrays.items()):
        raise RuntimeError("Incorrect feature dimensions")
    if not all(np.isfinite(a[np.r_[fd.tr, fd.va]]).all() for a in arrays.values()):
        raise RuntimeError("Nonfinite train/validation features")
    return arrays
