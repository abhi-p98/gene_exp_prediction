"""Configuration loading and unit enumeration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ge_gates.paths import CONFIGS, PROJECT_ROOT, get_paths, load_yaml, output_dir


def global_cfg() -> dict[str, Any]:
    g = load_yaml(CONFIGS / "global.yaml")
    # Allow paths.yaml / env to override embedded absolute paths from the original repo.
    paths = get_paths()
    if paths.get("feature_store"):
        g = dict(g)
        g["feature_store"] = paths["feature_store"]
    return g


def experiment_path(exp_id: str) -> Path:
    p = CONFIGS / "experiments" / f"{exp_id}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"no experiment config {p}")
    return p


def experiment_cfg(exp_id: str) -> dict[str, Any]:
    return load_yaml(experiment_path(exp_id))


def list_experiments() -> list[str]:
    return sorted(p.stem for p in (CONFIGS / "experiments").glob("*.yaml"))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mode_root(mode: str) -> Path:
    g = global_cfg()
    roots = g.get("mode_roots") or {"smoke": "smoke", "final": "runs"}
    if mode not in roots:
        raise ValueError(f"mode must be one of {list(roots)}")
    return output_dir() / roots[mode]


@dataclass(frozen=True)
class Unit:
    """One independent training/evaluation job: experiment x fold x model x seed x mode."""

    experiment: str
    fold: str
    model: str
    seed: int
    mode: str

    @property
    def key(self) -> str:
        return f"{self.experiment}|{self.fold}|{self.model}|{self.seed}|{self.mode}"

    @property
    def model_dirname(self) -> str:
        return self.model.replace("+", "_plus_")

    @property
    def dir(self) -> Path:
        return mode_root(self.mode) / self.experiment / self.fold / self.model_dirname / f"seed_{self.seed}"

    def to_row(self) -> dict[str, Any]:
        return {"experiment": self.experiment, "fold": self.fold, "model": self.model, "seed": self.seed, "mode": self.mode}

    @staticmethod
    def from_row(r: dict[str, Any]) -> "Unit":
        return Unit(str(r["experiment"]), str(r["fold"]), str(r["model"]), int(r["seed"]), str(r["mode"]))


def fold_cfg(exp: dict[str, Any], fold_id: str) -> dict[str, Any]:
    for f in exp["folds"]:
        if f["id"] == fold_id:
            return f
    raise KeyError(f"fold {fold_id} not in {exp['id']}")


def dump_json(path: Path, obj: Any) -> None:
    import numpy as np

    def _default(o: Any):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default) + "\n")
    tmp.replace(path)
