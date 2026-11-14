"""Project roots and external data-path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT_ROOT / "configs"
DEFAULT_PATHS_FILE = CONFIGS / "paths.yaml"
EXAMPLE_PATHS_FILE = CONFIGS / "paths.example.yaml"

_PATHS: dict[str, Any] | None = None


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text()) or {}


def paths_file() -> Path:
    env = os.environ.get("GE_GATES_PATHS")
    if env:
        return Path(env).expanduser().resolve()
    if DEFAULT_PATHS_FILE.is_file():
        return DEFAULT_PATHS_FILE
    return EXAMPLE_PATHS_FILE


def get_paths(*, reload: bool = False) -> dict[str, Any]:
    global _PATHS
    if _PATHS is not None and not reload:
        return _PATHS
    cfg = load_yaml(paths_file())
    # CLI / env overrides
    if os.environ.get("GE_GATES_FEATURE_STORE"):
        cfg["feature_store"] = os.environ["GE_GATES_FEATURE_STORE"]
    if os.environ.get("GE_GATES_OUTPUT_DIR"):
        cfg["output_dir"] = os.environ["GE_GATES_OUTPUT_DIR"]
    _PATHS = cfg
    return cfg


def resolve_path(value: str | Path | None, *, base: Path | None = None) -> Path | None:
    if value is None or value == "":
        return None
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = (base or PROJECT_ROOT) / p
    return p.resolve()


def feature_store_root() -> Path:
    cfg = get_paths()
    root = resolve_path(cfg.get("feature_store"))
    if root is None:
        raise FileNotFoundError(
            "feature_store path is not configured. Copy configs/paths.example.yaml "
            "to configs/paths.yaml and set feature_store, or set GE_GATES_FEATURE_STORE."
        )
    return root


def output_dir() -> Path:
    cfg = get_paths()
    return resolve_path(cfg.get("output_dir", "outputs")) or (PROJECT_ROOT / "outputs")


def orthologs_path() -> Path:
    cfg = get_paths()
    p = resolve_path(cfg.get("orthologs", "data/orthologs/orthologs_human_mouse_one2one.tsv"))
    assert p is not None
    return p


def source_paths(species: str) -> dict[str, Path]:
    """Optional raw-source map for rebuilding the feature store."""
    cfg = get_paths()
    block = (cfg.get("feature_sources") or {}).get(species) or {}
    return {k: resolve_path(v) for k, v in block.items() if v}  # type: ignore[misc]
