"""Execute one unit (experiment x fold x model x seed x mode) and write all of its outputs."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import metrics as M
from .config import FE_ROOT, Unit, dump_json, models_cfg, resolved_unit_config, sha256_file
from .store import store_dir
from .tasks import build_fold

OUTPUTS = ("config.json", "model.pt", "scalers.npz", "history.json", "predictions.parquet", "metrics.json", "runtime.json")
# observed/predicted_delta_y: value - gene mean over all evaluated biosamples of the split (E01 definition).
# observed/predicted_delta_ref_y: value - gene mean over the reference panel R (= training biosamples; LOBO state target).
PRED_COLUMNS = ["experiment", "model", "seed", "species", "species_train", "train_biosamples", "heldout_biosample",
                "biosample", "biosample_role", "split", "fold", "direction", "gene_id", "gene_symbol", "chromosome", "tss",
                "observed_y", "predicted_y", "observed_delta_y", "predicted_delta_y", "observed_delta_ref_y", "predicted_delta_ref_y",
                "mu_hat", "r_hat", "delta_hat", "ortholog_id"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slurm_env() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")}


def code_hashes() -> dict[str, Any]:
    from .models import locked_hashes

    fe_files = sorted((FE_ROOT / "fe").glob("*.py")) + [FE_ROOT / "run.py"]
    git = None
    with contextlib.suppress(Exception):
        git = subprocess.check_output(["git", "-C", str(FE_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    dirty = None
    if git:
        with contextlib.suppress(Exception):
            dirty = bool(subprocess.check_output(["git", "-C", str(FE_ROOT), "status", "--porcelain"], text=True).strip())
    return {"git_commit": git, "git_dirty": dirty,
            "fe_sha256": {str(p.relative_to(FE_ROOT)): sha256_file(p) for p in fe_files if p.exists()},
            "locked_sha256": locked_hashes()}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def is_done(u: Unit) -> bool:
    d = u.dir
    p = d / "DONE.json"
    if not p.exists():
        return False
    try:
        done = json.loads(p.read_text())
    except Exception:
        return False
    return all((d / f).exists() and (d / f).stat().st_size == done["files"][f]["bytes"] for f in done["files"])


def _deltas(df: pd.DataFrame, col: str) -> np.ndarray:
    return (df[col] - df.groupby(["split", "gene_id"])[col].transform("mean")).to_numpy()


def _deltas_ref(df: pd.DataFrame, col: str, reference: list[str]) -> np.ndarray:
    if not reference:
        return np.full(len(df), np.nan)
    ref_mean = df[df["biosample"].isin(reference)].groupby(["split", "gene_id"])[col].mean().rename("_ref")
    m = df[["split", "gene_id"]].join(ref_mean, on=["split", "gene_id"])["_ref"]
    return (df[col] - m).to_numpy()


def build_predictions(u: Unit, fd, fitted, family: str) -> pd.DataFrame:
    meta = fd.meta
    fold = fd.fold
    heldout = set(fold["heldout_biosamples"])
    split_sets = [("validation", fd.grp_va, fold["validation_biosamples"])]
    split_sets += [(s, g, fold["eval_biosamples"]) for s, g in fd.eval_grp.items()]
    frames = []
    for split, grp, bios in split_sets:
        rows = grp.reshape(-1)
        out = fitted["predict"](rows)
        f = pd.DataFrame({"row": rows})
        if family in ("f1c", "f1c_hes"):
            mu = out["mu_hat"].reshape(grp.shape)
            r = out["r_hat"].reshape(grp.shape)
            ref_cols = [j for j, b in enumerate(bios) if b in fold["reference_panel"]]
            if not ref_cols:
                raise RuntimeError(f"reference panel {fold['reference_panel']} absent from split {split} biosamples {bios}")
            delta = r - r[:, ref_cols].mean(axis=1, keepdims=True)
            f["mu_hat"], f["r_hat"], f["delta_hat"] = mu.reshape(-1), r.reshape(-1), delta.reshape(-1)
            f["predicted_y"] = (mu + delta).reshape(-1)
        else:
            f["predicted_y"] = out["predicted_y"]
            f["mu_hat"] = f["r_hat"] = f["delta_hat"] = np.nan
        f["split"] = split
        frames.append(f)
    P = pd.concat(frames, ignore_index=True)
    m = meta.iloc[P["row"].to_numpy()].reset_index(drop=True)
    P = pd.concat([P.reset_index(drop=True), m[["gene_id", "gene_symbol", "chromosome", "tss", "biosample", "species", "ortholog_id"]]], axis=1)
    P["observed_y"] = fd.y[P["row"].to_numpy()]
    if not np.isfinite(P["observed_y"]).all() or not np.isfinite(P["predicted_y"]).all():
        raise RuntimeError("non-finite observed/predicted values (sealed row leaked into prediction set?)")
    P["observed_delta_y"] = _deltas(P, "observed_y")
    P["predicted_delta_y"] = _deltas(P, "predicted_y")
    P["observed_delta_ref_y"] = _deltas_ref(P, "observed_y", fold["reference_panel"])
    P["predicted_delta_ref_y"] = _deltas_ref(P, "predicted_y", fold["reference_panel"])
    P["train_biosamples"] = "+".join(fold["train_biosamples"])
    P["heldout_biosample"] = "+".join(fold["heldout_biosamples"])
    P["biosample_role"] = np.where(P["biosample"].isin(heldout), "heldout",
                                   np.where(P["biosample"].isin(fold["train_biosamples"]), "train_panel", "eval_only"))
    P["experiment"], P["model"], P["seed"], P["fold"] = u.experiment, u.model, u.seed, u.fold
    P["direction"], P["species_train"] = fold["direction"], fd.exp["species_train"]
    return P[PRED_COLUMNS + ["row"]]


def unit_metrics(u: Unit, fd, P: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any]:
    fold = fd.fold
    out: dict[str, Any] = {"unit": u.to_row(), "splits": {}, "sanity": {}}
    for split, sub in P.groupby("split", sort=False):
        bios = fold["validation_biosamples"] if split == "validation" else fold["eval_biosamples"]
        ref = fold["reference_panel"]
        out["splits"][split] = M.split_metrics(sub, bios, fold["heldout_biosamples"] if split != "validation" else [], ref)
        if split != "validation":
            for ch, subc in sub.groupby("chromosome", sort=True):
                out["splits"][f"{split}|{ch}"] = M.split_metrics(subc, bios, fold["heldout_biosamples"], ref)
    va = P[P["split"] == "validation"]
    vm = float(((va["observed_y"] - va["predicted_y"]) ** 2).mean())
    out["sanity"]["validation_mse_recomputed"] = vm
    out["sanity"]["validation_mse_training"] = float(info["best_validation_mse"])
    out["sanity"]["validation_mse_abs_diff"] = abs(vm - float(info["best_validation_mse"]))
    if P["delta_hat"].notna().any():
        for split, sub in P.groupby("split", sort=False):
            ref = sub[sub["biosample"].isin(fold["reference_panel"])]
            out["sanity"][f"{split}|max_abs_mean_ref_delta_hat"] = float(ref.groupby("gene_id")["delta_hat"].mean().abs().max())
            out["sanity"][f"{split}|max_within_gene_mu_range"] = float(sub.groupby("gene_id")["mu_hat"].agg(lambda s: s.max() - s.min()).max())
    ref = fd.exp.get("reproduction_reference")
    if ref and u.fold == "all" and u.seed == 42 and u.model in ref.get("seed42_val_mse", {}):
        exp_v = float(ref["seed42_val_mse"][u.model])
        out["sanity"]["reproduction"] = {"reference": exp_v, "observed": float(info["best_validation_mse"]),
                                         "abs_diff": abs(exp_v - float(info["best_validation_mse"])),
                                         "pass": abs(exp_v - float(info["best_validation_mse"])) <= float(ref["tolerance"]),
                                         "source": ref["source"]}
    return out


def write_running(u: Unit) -> None:
    dump_json(u.dir / "RUNNING.json", {"started_utc": now(), "host": socket.gethostname(), "pid": os.getpid(), **slurm_env()})


def run_unit(u: Unit, unseal_final: bool = False, force: bool = False, fold_cache: dict | None = None, device=None) -> str:
    import torch

    from . import models as MD

    d = u.dir
    if is_done(u) and not force:
        print(f"[skip] {u.key} already DONE", flush=True)
        return "skipped"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("FAILED.json", "DONE.json"):
        (d / f).unlink(missing_ok=True)
    write_running(u)
    t0 = time.time()
    started = now()
    log_f = (d / "unit.log").open("a")
    status = "failed"
    try:
        with contextlib.redirect_stdout(Tee(sys.__stdout__, log_f)), contextlib.redirect_stderr(Tee(sys.__stderr__, log_f)):
            print(f"=== {u.key} start {started} host={socket.gethostname()} slurm={slurm_env()}", flush=True)
            if device is None:
                assert torch.cuda.is_available(), "CUDA required (submit through SLURM)"
                device = torch.device("cuda")
            mspec = models_cfg()[u.model]
            cache_key = (u.experiment, u.fold, u.mode, unseal_final)
            fold_cache = fold_cache if fold_cache is not None else {}
            if cache_key not in fold_cache:
                fold_cache.clear()
                fold_cache[cache_key] = build_fold(u.experiment, u.fold, u.mode, unseal_final)
            fd = fold_cache[cache_key]
            print(f"fold audit: {json.dumps(fd.audit)}", flush=True)
            fd.hide_eval_targets()
            if fd.cross_species:
                assert np.isnan(fd.y[fd._hidden_rows]).all(), "target-species targets visible during fitting"
            fitted = MD.fit(mspec["family"], mspec["inputs"], fd, u.seed, device)
            fd.reveal_eval_targets()
            info = fitted["info"]
            print(f"trained {u.model} seed={u.seed} best_epoch={info.get('best_epoch')} val_mse={info['best_validation_mse']:.6f}", flush=True)
            P = build_predictions(u, fd, fitted, mspec["family"])
            met = unit_metrics(u, fd, P, info)
            used_keys = {"f1c": ["C", "H_row15"], "f1c_hes": ["C", "H_row15", "E"], "gated_es": ["C", "E"],
                         "f0_concat": ["C", "H_row15"]}.get(mspec["family"], mspec["inputs"])
            np.savez(d / "scalers.npz", **{f"{k}__{s}": v for k in used_keys for s, v in fd.scaler_stats[k].items()})
            torch.save(fitted["model"].state_dict(), d / "model.pt")
            dump_json(d / "history.json", info)
            P.drop(columns=["row"]).to_parquet(d / "predictions.parquet", index=False)
            dump_json(d / "metrics.json", met)
            cfg = resolved_unit_config(u)
            cfg["fold_audit"] = fd.audit
            cfg["unseal_final"] = bool(unseal_final)
            dump_json(d / "config.json", cfg)
            dump_json(d / "runtime.json", {
                "started_utc": started, "finished_utc": now(), "seconds": time.time() - t0,
                "host": socket.gethostname(), "pid": os.getpid(), **slurm_env(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "feature_store_manifest_sha256": ({sp: sha256_file(store_dir(sp) / "manifest.json")
                                                   for sp in (fd.exp["species_train"], fd.exp["species_eval"])}
                                                  if fd.cross_species else sha256_file(store_dir(fd.species) / "manifest.json")),
                "evaluated_splits": fd.audit["evaluated_splits"], "sealed_splits": fd.audit["sealed_splits"],
                **code_hashes(),
            })
            dump_json(d / "DONE.json", {"finished_utc": now(),
                                        "files": {f: {"bytes": (d / f).stat().st_size, "sha256": sha256_file(d / f)} for f in OUTPUTS}})
            status = "done"
            rep = met["sanity"].get("reproduction")
            print(f"=== {u.key} DONE in {time.time() - t0:.1f}s" + (f" reproduction={rep}" if rep else ""), flush=True)
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        log_f.write(tb)
        dump_json(d / "FAILED.json", {"failed_utc": now(), "error": repr(e), "traceback": tb, **slurm_env()})
        print(f"=== {u.key} FAILED: {e!r}", file=sys.__stderr__, flush=True)
    finally:
        log_f.close()
        (d / "RUNNING.json").unlink(missing_ok=True)
    return status
