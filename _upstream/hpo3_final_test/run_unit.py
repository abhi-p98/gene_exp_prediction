"""Train one tuned gate on chr4 validation and score held-out final-test chromosomes."""

from __future__ import annotations

import fcntl
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import fold_cache as local_fold_cache
from ft_paths import (
    BASELINE,
    HUMAN_FINAL,
    HPO3,
    MODELS,
    MOUSE_FINAL,
    OUTPUTS,
    PRIMARY_SCOPE,
    ROOT,
    dump_json,
    unit_dir,
)

# Local fold_cache must not be shadowed by hpo3_per_fold.fold_cache.
assert local_fold_cache.__file__.startswith(str(ROOT)), local_fold_cache.__file__
cache_stats = local_fold_cache.cache_stats
get_fold_arrays = local_fold_cache.get_fold_arrays

from catalog import winner_for  # noqa: E402
from cfg_patch import inspect_dropout, patched_train_cfg  # noqa: E402
from train_unit import _config_id, _train_with_history  # noqa: E402
if str(ROOT) in __import__("sys").path:
    __import__("sys").path.remove(str(ROOT))
__import__("sys").path.insert(0, str(ROOT))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _sha256_file(path: Path) -> str:
    from fe.config import sha256_file

    return sha256_file(path)


def done_valid(directory: Path, expected_task: dict) -> bool:
    marker = directory / "DONE.json"
    if not marker.exists():
        return False
    done = __import__("json").loads(marker.read_text())
    if done.get("task") != expected_task:
        return False
    attempt = directory / done["attempt"]
    if not attempt.is_dir():
        return False
    files = done.get("files") or {}
    if set(files) != set(OUTPUTS):
        return False
    return all((attempt / name).is_file() and _sha256_file(attempt / name) == digest for name, digest in files.items())


def _assert_test_membership(fd, experiment: str, fold: str) -> dict[str, Any]:
    final_rows = fd.eval_rows.get("final")
    _require(final_rows is not None and len(final_rows) > 0, f"missing final rows for {experiment}/{fold}")
    meta = fd.meta.iloc[final_rows]
    chroms = sorted(set(meta.chromosome.astype(str)))
    species = sorted(set(meta.species.astype(str)))
    expected = list(HUMAN_FINAL) if fd.exp["species_eval"] == "human" else list(MOUSE_FINAL)
    _require(chroms == sorted(expected), f"final chromosomes {chroms} != {expected}")
    _require(species == [fd.exp["species_eval"]], f"final species {species} != {[fd.exp['species_eval']]}")
    va_chroms = sorted(set(fd.meta.iloc[fd.va].chromosome.astype(str)))
    _require(va_chroms == ["chr4"], f"validation leakage: expected chr4, got {va_chroms}")
    tr_species = sorted(set(fd.meta.iloc[fd.tr].species.astype(str)))
    va_species = sorted(set(fd.meta.iloc[fd.va].species.astype(str)))
    _require(tr_species == [fd.exp["species_train"]], f"train species leakage {tr_species}")
    _require(va_species == [fd.exp["species_train"]], f"validation species leakage {va_species}")
    # Final (species, chromosome) pairs must not appear in train/validation.
    # Cross-species folds reuse chromosome names across genomes (e.g. human chr3
    # in train vs mouse chr3 in final); that is not leakage.
    train_val_meta = fd.meta.iloc[np.r_[fd.tr, fd.va]]
    train_val_keys = set(zip(train_val_meta.species.astype(str), train_val_meta.chromosome.astype(str)))
    final_keys = set(zip(meta.species.astype(str), meta.chromosome.astype(str)))
    overlap = sorted(train_val_keys.intersection(final_keys))
    _require(not overlap, f"final (species, chromosome) leaked into train/val: {overlap}")
    return {
        "final_chromosomes": chroms,
        "final_species": species,
        "n_final_rows": int(len(final_rows)),
        "n_final_genes": int(meta.gene_id.nunique()),
        "n_train_rows": int(len(fd.tr)),
        "n_validation_rows": int(len(fd.va)),
        "validation_chromosomes": va_chroms,
        "cross_species": bool(fd.cross_species),
        "species_train": fd.exp["species_train"],
        "species_eval": fd.exp["species_eval"],
    }


def _primary_block(metrics: dict, experiment: str, fold: str) -> dict[str, float]:
    scope = PRIMARY_SCOPE[(experiment, fold)]
    final = metrics["splits"]["final"]
    kind, name = scope.split("/", 1)
    block = (final.get(kind) or {}).get(name)
    _require(isinstance(block, dict) and "mse" in block, f"missing primary scope {scope}")
    out = {k: float(v) for k, v in block.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if "rmse" not in out and "mse" in out:
        out["rmse"] = float(math.sqrt(out["mse"]))
    return out


def run_unit(
    model: str,
    experiment: str,
    fold: str,
    seed: int,
    *,
    smoke: bool = False,
    force: bool = False,
    fd=None,
    arrays: dict | None = None,
) -> dict[str, Any]:
    if model not in MODELS:
        raise ValueError(f"unsupported model {model}")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("final-test units require a SLURM GPU allocation")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if (fd is None) ^ (arrays is None):
        raise ValueError("fd and arrays must both be provided or both omitted")

    winner = winner_for(model, experiment, fold)
    hp = {
        "lr": float(winner["learning_rate"]),
        "weight_decay": float(winner["weight_decay"]),
        "dropout": float(winner["dropout"]),
    }
    config_id = _config_id(hp)
    _require(config_id == winner["config_id"], f"config_id drift: {config_id} vs {winner['config_id']}")

    task = {
        "extension": "hpo3_final_test",
        "model": model,
        "experiment": experiment,
        "fold": fold,
        "seed": int(seed),
        "mode": "final",
        "config_id": config_id,
        "best_optuna_trial": int(winner["best_optuna_trial"]),
        "learning_rate": hp["lr"],
        "weight_decay": hp["weight_decay"],
        "dropout": hp["dropout"],
        "smoke": bool(smoke),
    }
    directory = unit_dir(model, experiment, fold, seed, config_id, smoke=smoke)
    directory.mkdir(parents=True, exist_ok=True)

    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if done_valid(directory, task) and not force:
            return {"status": "already_done", "task": task, "output_dir": str(directory)}

        previous = sorted(directory.glob("attempt_*"))
        if previous and not force and not done_valid(directory, task):
            raise RuntimeError(f"incomplete prior attempt under {directory}; pass force=True to retry")
        attempt = directory / f"attempt_{len(previous) + 1:04d}"
        attempt.mkdir(exist_ok=False)
        dump_json(directory / "identity.json", task)
        dump_json(attempt / "RUNNING.json", {"task": task, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})

        t0 = time.time()
        device = torch.device("cuda")
        used_cache = fd is not None
        try:
            if fd is None:
                fd, arrays = get_fold_arrays(experiment, fold, final=True)
            membership = _assert_test_membership(fd, experiment, fold)

            from registry import SPECS, make_model, predict

            fd.hide_eval_targets()
            with patched_train_cfg(hp) as applied:
                net = make_model(model, seed)
                dropouts = inspect_dropout(net)
                if abs(float(applied["dropout"])) > 1e-12 and not dropouts:
                    raise RuntimeError("dropout requested but no Dropout modules found")
                if dropouts and max(abs(d - float(applied["dropout"])) for d in dropouts) > 1e-9:
                    raise RuntimeError(
                        f"Dropout patch ineffective: requested {applied['dropout']}, observed {dropouts}"
                    )
                net, best_epoch, best_mse, epochs = _train_with_history(
                    net, arrays, model, fd, device, seed, applied,
                )
            fd.reveal_eval_targets()

            fitted = {
                "model": net,
                "info": {
                    "best_epoch": int(best_epoch),
                    "best_validation_mse": float(best_mse),
                    "trainer": (
                        "phase4a_common.train_pair" if model.startswith("GES_") else "phase4a_common.train_flat"
                    ),
                    "trainable_params": int(SPECS[model][3]),
                    "dropout_modules": dropouts,
                    "epochs": epochs,
                },
                "predict": lambda rows, _net=net, _model=model, _arrays=arrays, _device=device: {
                    "predicted_y": predict(_net, _model, _arrays, rows, _device)
                },
            }

            from fe.config import Unit
            from fe.unit import build_predictions, unit_metrics

            unit = Unit(experiment, fold, model, seed, "final")
            predictions = build_predictions(unit, fd, fitted, "original_gate")
            metrics = unit_metrics(unit, fd, predictions, fitted["info"])
            val_diff = float(metrics["sanity"]["validation_mse_abs_diff"])
            _require(val_diff <= 1e-6, f"validation MSE disagrees with checkpoint: {val_diff}")
            # Final split must be present and scored.
            _require("final" in metrics["splits"], "metrics missing final split")
            primary = _primary_block(metrics, experiment, fold)

            # Chromosome membership from predictions.
            final_pred = predictions[predictions["split"].astype(str) == "final"]
            pred_chroms = sorted(set(final_pred["chromosome"].astype(str)))
            expected_chroms = list(HUMAN_FINAL if fd.exp["species_eval"] == "human" else MOUSE_FINAL)
            _require(pred_chroms == sorted(expected_chroms), f"prediction chroms {pred_chroms}")

            dump_json(attempt / "config.json", {
                "task": task,
                "hyperparameters": {
                    "lr": float(applied["lr"]),
                    "weight_decay": float(applied["weight_decay"]),
                    "dropout": float(applied["dropout"]),
                    "batch_size": int(BASELINE["batch_size"]),
                    "max_epochs": int(BASELINE["max_epochs"]),
                    "patience": int(BASELINE["patience"]),
                    "gate_bias_init": float(BASELINE["gate_bias_init"]),
                    "optimizer": "AdamW",
                    "scheduler": None,
                },
                "hpo3_winner": {
                    "best_optuna_trial": winner["best_optuna_trial"],
                    "hpo_validation_mse_mean": winner["hpo_validation_mse_mean"],
                    "config_id": config_id,
                },
                "fold_audit": fd.audit,
                "membership": membership,
                "primary_final_scope": PRIMARY_SCOPE[(experiment, fold)],
                "selection": "source-training-panel chr4 MSE; improvement < best - 1e-12",
            })
            torch.save(net.state_dict(), attempt / "model.pt")
            np.savez(
                attempt / "scalers.npz",
                **{f"{key}__{stat}": value for key, stats in fd.scaler_stats.items() for stat, value in stats.items()},
            )
            dump_json(attempt / "history.json", fitted["info"])
            predictions.drop(columns="row").to_parquet(attempt / "predictions.parquet", index=False)
            dump_json(attempt / "metrics.json", metrics)
            dump_json(attempt / "runtime.json", {
                "seconds": time.time() - t0,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "fold_cache_used": bool(used_cache),
                "fold_cache_stats": cache_stats(),
            })
            dump_json(directory / "DONE.json", {
                "task": task,
                "attempt": attempt.name,
                "files": {name: _sha256_file(attempt / name) for name in OUTPUTS},
                "primary_final_scope": PRIMARY_SCOPE[(experiment, fold)],
                "primary_final_metrics": primary,
                "best_validation_mse": float(best_mse),
            })
            return {
                "status": "trained",
                "task": task,
                "output_dir": str(directory),
                "attempt": attempt.name,
                "best_validation_mse": float(best_mse),
                "primary_final_metrics": primary,
            }
        except Exception as error:
            dump_json(attempt / "FAILED.json", {"task": task, "error": repr(error)})
            raise
        finally:
            (attempt / "RUNNING.json").unlink(missing_ok=True)
            try:
                fd.reveal_eval_targets()
            except Exception:
                pass
