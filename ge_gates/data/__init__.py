"""Feature store, folds, and scaling."""

from ge_gates.data.folds import FoldData, build_fold
from ge_gates.data.scaling import scaled_arrays
from ge_gates.data.store import load as load_store

__all__ = ["FoldData", "build_fold", "scaled_arrays", "load_store"]
