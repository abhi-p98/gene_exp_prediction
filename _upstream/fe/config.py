"""Configuration loading and unit enumeration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FE_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = FE_ROOT / "configs"


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def global_cfg() -> dict[str, Any]:
    return load_yaml(CONFIGS / "global.yaml")


def models_cfg() -> dict[str, Any]:
    d = load_yaml(CONFIGS / "models.yaml")
    return {**d["models"], **d.get("optional_models", {})}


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
    if mode not in g["mode_roots"]:
        raise ValueError(f"mode must be one of {list(g['mode_roots'])}")
    return FE_ROOT / g["mode_roots"][mode]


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


def enumerate_units(exp_id: str, mode: str, models: list[str] | None = None, seeds: list[int] | None = None,
                    folds: list[str] | None = None) -> list[Unit]:
    exp = experiment_cfg(exp_id)
    all_models = exp["models"]
    all_seeds = exp.get("seeds") or global_cfg()["seeds"]
    all_folds = [f["id"] for f in exp["folds"]]
    for name, sel, universe in (("model", models, all_models), ("seed", seeds, all_seeds), ("fold", folds, all_folds)):
        if sel:
            bad = [s for s in sel if s not in universe]
            if bad:
                raise ValueError(f"{name}(s) {bad} not in experiment {exp_id}: {universe}")
    ms = models or all_models
    ss = seeds or all_seeds
    fs = folds or all_folds
    # fold-major then model then seed: array shards stay homogeneous in (fold, model) so data/scalers load once.
    return [Unit(exp_id, f, m, int(s), mode) for f in fs for m in ms for s in ss]


def resolved_unit_config(u: Unit) -> dict[str, Any]:
    exp = experiment_cfg(u.experiment)
    return {
        "unit": u.to_row(),
        "experiment": {k: v for k, v in exp.items() if k != "folds"},
        "fold": fold_cfg(exp, u.fold),
        "model": {"name": u.model, **models_cfg()[u.model]},
        "global": global_cfg(),
        "config_sha256": {
            "global.yaml": sha256_file(CONFIGS / "global.yaml"),
            "models.yaml": sha256_file(CONFIGS / "models.yaml"),
            f"experiments/{u.experiment}.yaml": sha256_file(experiment_path(u.experiment)),
        },
    }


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
