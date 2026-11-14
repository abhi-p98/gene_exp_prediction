"""Shared constants for HiCFoundation extraction (config-driven)."""

from __future__ import annotations

from pathlib import Path

import yaml


def _work() -> Path:
    from extraction.config import work_dir

    return work_dir()


REPO_ROOT = Path(__file__).resolve().parents[2]  # fallback: extraction/
try:
    REPO_ROOT = _work()
except Exception:
    pass

CONFIG_PATH = REPO_ROOT / "configs" / "human_pilot.yaml"
RESOLUTION_BP = 5000


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or CONFIG_PATH
    with cfg_path.open() as f:
        return yaml.safe_load(f)


def repo_path(relative: str) -> Path:
    return REPO_ROOT / relative
