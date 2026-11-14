"""Protocol locks, exact fold reuse, and isolated future execution."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from registry import DIMS, DIRECTIONAL, FE, REPO, ROOT, SPECS, THREE, historical_run, model_rows
from fe.config import dump_json, experiment_cfg, global_cfg, sha256_file
from fe import store
from fe.tasks import build_fold

EXPERIMENTS = (
    "E03_human_lobo", "E04_mouse_chrom", "E06_mouse_xbio",
    "E07_cross_species", "E08_cross_species_reverse",
)
COUNTS = dict(zip(EXPERIMENTS, (660, 220, 440, 220, 220)))
HISTORICAL_SEEDS = (42, 17, 23, 31, 47)
MANIFESTS = {
    exp: FE / "manifests" / filename for exp, filename in zip(EXPERIMENTS, (
        "E03_human_lobo__final__20260929T144434Z.tsv",
        "E04_mouse_chrom__final__20260929T181102Z.tsv",
        "E06_mouse_xbio__final__20260929T204040Z.tsv",
        "E07_cross_species__final__20260929T214346Z.tsv",
        "E08_cross_species_reverse__final__20260930T015821Z.tsv",
    ))
}
OUTPUTS = ("config.json", "model.pt", "scalers.npz", "history.json",
           "predictions.parquet", "metrics.json", "runtime.json")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def recover_seeds():
    seeds = None
    for exp, path in MANIFESTS.items():
        frame = pd.read_csv(path, sep="\t")
        require(set(frame.experiment) == {exp} and set(frame["mode"]) == {"final"},
                f"Wrong historical manifest identity: {path}")
        observed = frame.seed.drop_duplicates().astype(int).tolist()
        require(len(observed) == 20 and len(set(observed)) == 20, f"Not 20 distinct seeds: {path}")
        require(seeds is None or observed == seeds, f"Historical manifest seed order differs: {path}")
        expected = {(f["id"], m, s) for f in experiment_cfg(exp)["folds"]
                    for m in frame.model.unique() for s in observed}
        actual = list(frame[["fold", "model", "seed"]].itertuples(index=False, name=None))
        require(len(actual) == len(set(actual)) and set(actual) == expected,
                f"Incomplete historical seed/fold grid: {path}")
        seeds = observed
    require(global_cfg()["seeds_frozen"] and seeds == global_cfg()["seeds"],
            "Manifest seeds disagree with frozen global config")
    return {"seeds": seeds, "recovered_from": {e: str(p.relative_to(REPO)) for e, p in MANIFESTS.items()}}


def source_paths():
    paths = set(MANIFESTS.values())
    paths.update((FE / "configs").glob("*.yaml"))
    paths.update(FE / "configs/experiments" / f"{e}.yaml" for e in EXPERIMENTS)
    for directory in (FE / "fe", THREE / "scripts", DIRECTIONAL / "scripts",
                      REPO / "experiments/chrombert_phase4a/scripts",
                      REPO / "experiments/phase3b_baseline_state_fusion/scripts",
                      REPO / "experiments/phase3e_centered_dual_state/scripts",
                      REPO / "experiments/chrombert_phase3a/scripts"):
        paths.update(directory.glob("*.py"))
    paths.update(ROOT.glob("*.py"))
    paths.update((THREE / "config.json", THREE / "PHASE0_REPORT.md",
                  THREE / "PHASE1_REPORT.md", DIRECTIONAL / "SCALAR_GATED_ES_REPORT.md",
                  THREE / "artifacts/decision.json", THREE / "artifacts/source_manifest.json",
                  DIRECTIONAL / "artifacts/implementation_manifest.json",
                  DIRECTIONAL / "artifacts/source_manifest.json", DIRECTIONAL / "artifacts/resume_audit.json",
                  REPO / "experiments/phase3c_f1c_protocol_lock/final_split_plan.json",
                  FE / "mouse_prep/cohort_lock/lock.json",
                  FE / "mouse_prep/cohort_lock/mouse_split_plan.json",
                  FE / "mouse_prep/orthologs/orthologs_human_mouse_one2one.tsv",
                  REPO / "experiments/phase3e_centered_dual_state/checkpoints/scalers_train14.npz"))
    for name in SPECS:
        for seed in HISTORICAL_SEEDS:
            directory = historical_run(name, seed)
            paths.update(directory / f for f in ("selected.pt", "selection.json", "metrics.csv",
                                                  "predictions.npz", "complete.json"))
            if not name.startswith("GES_"):
                paths.add(directory / "parameters.json")
    return sorted(paths)


def task_rows(lock):
    rows = []
    for exp in EXPERIMENTS:
        for fold in lock["experiments"][exp]["folds"]:
            for name in SPECS:
                for seed in lock["seeds"]:
                    rows.append({
                        "task_id": len(rows), "experiment": exp, "fold": fold["id"], "model": name,
                        "seed": seed, "mode": "final", "lock_id": lock["lock_id"],
                        "output_dir": str(ROOT / "results" / exp / fold["id"] / name / f"seed_{seed}"),
                    })
    require(len(rows) == 1760 and Counter(r["experiment"] for r in rows) == COUNTS, "Wrong 1,760-task grid")
    require(len({r["output_dir"] for r in rows}) == 1760, "Output collision")
    return rows


def create_lock():
    from registry import originals

    originals()
    seeds = recover_seeds()
    data = {}
    for species in ("human", "mouse"):
        verification = store.verify(species, full_hash=True)
        require(verification["ok"], f"Store fingerprint verification failed: {verification}")
        directory = store.store_dir(species)
        manifest = json.loads((directory / "manifest.json").read_text())
        data[species] = {
            "store_manifest": str((directory / "manifest.json").relative_to(REPO)),
            "manifest_sha256": sha256_file(directory / "manifest.json"),
            "n_rows": manifest["n_rows"], "arrays": manifest["arrays"],
            "frozen_source_provenance": manifest["sources"], "alignment_audit": manifest["audit"],
        }
    data["folds"] = {}
    for exp in EXPERIMENTS:
        for fold in experiment_cfg(exp)["folds"]:
            fd = load_fold(exp, fold["id"])
            data["folds"][f"{exp}/{fold['id']}"] = fold_inventory(fd)
            del fd
    registry = model_rows()
    for row in registry:
        row["source_sha256"] = sha256_file(REPO / row["source"])
    import shared
    from fe.models import locked

    training = dict(shared.TRAIN_CFG)
    require(training == dict(locked()["p4"].TRAIN_CFG), "Original training configurations disagree")
    archived = {}
    decision = json.loads((THREE / "artifacts/decision.json").read_text())
    directional = json.loads((DIRECTIONAL / "artifacts/implementation_manifest.json").read_text())
    for base, records, names in (
        (THREE, decision["code_hashes"], ("scripts/models.py", "scripts/shared.py", "config.json")),
        (DIRECTIONAL, directional, ("scripts/directional.py", "scripts/infrastructure.py", "scripts/training.py")),
    ):
        for name in names:
            require(sha256_file(base / name) == records[name], f"Original archived implementation drift: {base / name}")
            archived[str((base / name).relative_to(REPO))] = records[name]
    old_sources = json.loads((DIRECTIONAL / "artifacts/source_manifest.json").read_text())
    for relative, checksum in old_sources.items():
        if relative.endswith(".py") and any(x in relative for x in (
            "chrombert_phase4a/scripts/", "phase3b_baseline_state_fusion/scripts/")):
            require(sha256_file(REPO / relative) == checksum, f"Archived adapter/head/trainer drift: {relative}")
            archived[relative] = checksum
    lock = {
        "extension": "original_gates_v1", "phase": "P0", "training_authorized": False,
        "seeds": seeds["seeds"], "target": global_cfg()["target"],
        "experiments": {e: experiment_cfg(e) for e in EXPERIMENTS},
        "training": training, "selection": "source-training-panel chr4 MSE; improvement < best - 1e-12",
        "h_preprocessing": {
            "choice": "original_row15", "authorization": "Explicit user choice during P0, 2026-10-20",
            "fit": "all 15 float32 TSS-row tokens of source training rows only",
            "transform": "center token 7; native target H with source-only scaler cross-species",
            "departure_from_final_simple_fusion": "H_row15 instead of H_center; no split or projection change",
        },
        "matches_archived_original_sha256": archived,
        "p0_policy": "No training; no final prediction or scoring; historical checkpoint replay on chr4 only",
        "data_manifest_sha256": digest(data), "registry_sha256": hashlib.sha256(csv_text(registry).encode()).hexdigest(),
        "seeds_sha256": digest(seeds), "expected_tasks": COUNTS,
        "source_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in source_paths()},
    }
    lock["lock_id"] = digest(lock)
    payloads = {
        "MODEL_REGISTRY.csv": csv_text(registry),
        "SEEDS.json": json.dumps(seeds, indent=2) + "\n",
        "DATA_MANIFEST.json": json.dumps(data, indent=2) + "\n",
        "PROTOCOL_LOCK.json": json.dumps(lock, indent=2) + "\n",
        "TASK_MANIFEST.csv": csv_text(task_rows(lock)),
    }
    for filename, text in payloads.items():
        path = ROOT / filename
        require(not path.exists() or path.read_text() == text,
                f"Refusing to replace a different lock: {path}. Review changes and archive the extension before relocking.")
    for filename, text in payloads.items():
        path = ROOT / filename
        if not path.exists():
            path.write_text(text)
    return lock


def verify_lock(full_data=False):
    lock = json.loads((ROOT / "PROTOCOL_LOCK.json").read_text())
    require(lock["lock_id"] == digest({k: v for k, v in lock.items() if k != "lock_id"}), "Protocol lock tampered")
    for relative, expected in lock["source_sha256"].items():
        require(sha256_file(REPO / relative) == expected, f"Source changed since lock: {relative}")
    require(sha256_file(ROOT / "MODEL_REGISTRY.csv") == lock["registry_sha256"], "Registry changed")
    require(digest(json.loads((ROOT / "SEEDS.json").read_text())) == lock["seeds_sha256"], "Seeds changed")
    data = json.loads((ROOT / "DATA_MANIFEST.json").read_text())
    require(digest(data) == lock["data_manifest_sha256"], "Dataset lock changed")
    for species in ("human", "mouse"):
        item = data[species]
        require(sha256_file(REPO / item["store_manifest"]) == item["manifest_sha256"], "Store manifest changed")
        if full_data:
            require(store.verify(species, full_hash=True)["ok"], f"Store bytes changed: {species}")
    require((ROOT / "TASK_MANIFEST.csv").read_text() == csv_text(task_rows(lock)), "Task manifest changed")
    require(recover_seeds()["seeds"] == lock["seeds"], "Frozen seeds changed")
    return lock


def load_fold(exp, fold, final=False):
    require(exp in EXPERIMENTS or exp == "E01_human_chrom", f"Unsupported experiment {exp}")
    fd = build_fold(exp, fold, "final" if final else "smoke", unseal_final=final,
                    need=("C", "H_center", "E"))
    # P0 uses source-validation rows only; development remains unscored and final stays sealed.
    if not final:
        fd.eval_rows.clear()
        fd.eval_grp.clear()
    return fd


def identity_hash(meta):
    columns = ["species", "gene_id", "chromosome", "biosample"]
    return hashlib.sha256(meta[columns].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def fold_inventory(fd):
    exp = fd.exp
    native = store.load(exp["species_eval"], need=())["meta"]
    final = native[native.chromosome.isin(exp["splits"]["eval"]["final"])
                   & native.biosample.isin(fd.fold["eval_biosamples"])].copy()
    if fd.cross_species:
        xs = exp["cross_species"]
        orth = pd.read_csv(REPO / xs["orthologs"], sep="\t")
        src = store.load(exp["species_train"], need=())["meta"]
        src_ids = set(src.gene_id.str.split(".").str[0])
        orth = orth[(orth.orthology_type == "ortholog_one2one")
                    & orth[f"{exp['species_train']}_gene"].isin(src_ids)]
        final = final[final.gene_id.str.split(".").str[0].isin(orth[f"{exp['species_eval']}_gene"])]
    expected = exp["splits"]["expected_gene_counts"]
    require(final.gene_id.nunique() == expected["final"], "Final metadata gene count mismatch (no scoring)")
    require(len(final) == expected["final"] * len(fd.fold["eval_biosamples"]), "Final metadata panel incomplete")
    return {
        "train_rows": len(fd.tr), "validation_rows": len(fd.va),
        "train_identity_sha256": identity_hash(fd.meta.iloc[fd.tr]),
        "validation_identity_sha256": identity_hash(fd.meta.iloc[fd.va]),
        "train_row_indices_sha256": array_hash(fd.tr), "validation_row_indices_sha256": array_hash(fd.va),
        "final_metadata_rows": len(final), "final_metadata_genes": int(final.gene_id.nunique()),
        "final_identity_sha256": identity_hash(final),
        "final_chromosomes": exp["splits"]["eval"]["final"], "direction": fd.fold["direction"],
        "feature_dims": DIMS, "loader_audit": fd.audit,
    }


def scaled_arrays(fd):
    arrays = {"C": fd.scaled("C"), "E": fd.scaled("E")}
    if fd.cross_species:
        rows = store.load(fd.exp["species_train"], need=("H_row",))["H_row"]
        require(np.all(fd.meta.iloc[fd.tr].species == fd.exp["species_train"]), "H scaler includes target rows")
        scaler = StandardScaler().fit(np.asarray(rows[fd.tr], np.float32).reshape(-1, 1024))
        h = scaler.transform(np.asarray(fd._store["H_center"], np.float32)).astype(np.float32)
        fd.scaler_stats["H_row15"] = {
            "mean": scaler.mean_, "scale": scaler.scale_, "n_fit_rows": np.asarray(len(fd.tr)),
        }
    else:
        fd._store["H_row"] = store.load(fd.species, need=("H_row",))["H_row"]
        h = fd.scaled("H_row15")
    arrays["H"] = h
    if len(fd.sealed_rows):
        arrays["H"][fd.sealed_rows] = np.nan
    require(all(a.shape == (len(fd.meta), DIMS[k]) for k, a in arrays.items()), "Incorrect feature dimensions")
    require(all(np.isfinite(a[np.r_[fd.tr, fd.va]]).all() for a in arrays.values()), "Nonfinite train/validation features")
    return arrays


def fit_original(name, seed, fd, arrays, device):
    from registry import make_model, predict
    from fe.models import locked

    model = make_model(name, seed)
    trainer = locked()["p4"]
    if name.startswith("GES_"):
        _, target, source, _ = SPECS[name]
        model, epoch, mse = trainer.train_pair(model, arrays[target], arrays[source], fd.y, fd.tr, fd.va, device, seed)
    else:
        x = np.concatenate([arrays[k] for k in DIMS], axis=1)
        model, epoch, mse = trainer.train_flat(model, x, fd.y, fd.tr, fd.va, device, seed)
    return {"model": model, "info": {"best_epoch": epoch, "best_validation_mse": mse,
                                    "trainer": model_rows()[list(SPECS).index(name)]["trainer"],
                                    "trainable_params": SPECS[name][3]},
            "predict": lambda rows: {"predicted_y": predict(model, name, arrays, rows, device)}}


def done_valid(directory, row):
    marker = directory / "DONE.json"
    if not marker.exists():
        return False
    done = json.loads(marker.read_text())
    require(done["task"] == row, f"Completion identity mismatch: {directory}")
    attempt = directory / done["attempt"]
    require(attempt.parent == directory and attempt.name.startswith("attempt_"), "Invalid attempt path")
    require(set(done["files"]) == set(OUTPUTS), "Incomplete output inventory")
    for name, fingerprint in done["files"].items():
        require(sha256_file(attempt / name) == fingerprint, f"Corrupt completed output: {attempt / name}")
    return True


def run_task(task_id, authorize_training=False, unseal_final=False, retry=False):
    import torch
    from fe.unit import build_predictions, unit_metrics
    from fe.config import Unit

    require(authorize_training and unseal_final, "P0 is preflight only; later training needs explicit --authorize-training --unseal-final")
    require(os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available(), "GPU work requires a SLURM GPU allocation")
    lock = verify_lock(full_data=True)
    evidence = json.loads((ROOT / "preflight/GPU.json").read_text())
    require(evidence["status"] == "P0_PASS" and evidence["lock_id"] == lock["lock_id"], "P0 has not passed for this lock")
    rows = task_rows(lock)
    require(0 <= task_id < len(rows), "Task index out of range")
    row = rows[task_id]
    directory = Path(row["output_dir"])
    require(directory.is_relative_to(ROOT / "results"), "Output escapes extension")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = directory / "identity.json"
        if identity.exists():
            require(json.loads(identity.read_text()) == row, "Output identity/scaler/protocol mismatch")
        else:
            require(not list(directory.glob("attempt_*")) and not (directory / "DONE.json").exists(),
                    "Orphan outputs without identity; manual review required")
            dump_json(identity, row)
        if done_valid(directory, row):
            print(f"VERIFIED DONE {task_id}", flush=True)
            return
        previous = sorted(directory.glob("attempt_*"))
        require(not previous or retry, "Incomplete/failed attempt; explicit --retry required (old attempt is retained)")
        attempt = directory / f"attempt_{len(previous) + 1:04d}"
        attempt.mkdir()
        dump_json(attempt / "RUNNING.json", {"task": row, "slurm_job_id": os.environ["SLURM_JOB_ID"]})
        try:
            fd = load_fold(row["experiment"], row["fold"], final=True)
            arrays = scaled_arrays(fd)
            fd.hide_eval_targets()
            fitted = fit_original(row["model"], row["seed"], fd, arrays, torch.device("cuda"))
            fd.reveal_eval_targets()
            unit = Unit(row["experiment"], row["fold"], row["model"], row["seed"], "final")
            predictions = build_predictions(unit, fd, fitted, "original_gate")
            metrics = unit_metrics(unit, fd, predictions, fitted["info"])
            require(metrics["sanity"]["validation_mse_abs_diff"] <= 1e-6,
                    "Saved prediction MSE disagrees with selected checkpoint")
            dump_json(attempt / "config.json", {"task": row, "protocol": lock, "fold_audit": fd.audit})
            torch.save(fitted["model"].state_dict(), attempt / "model.pt")
            np.savez(attempt / "scalers.npz", **{f"{k}__{s}": v for k, stats in fd.scaler_stats.items() for s, v in stats.items()})
            dump_json(attempt / "history.json", fitted["info"])
            predictions.drop(columns="row").to_parquet(attempt / "predictions.parquet", index=False)
            dump_json(attempt / "metrics.json", metrics)
            dump_json(attempt / "runtime.json", {"slurm_job_id": os.environ["SLURM_JOB_ID"],
                                                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__})
            dump_json(directory / "DONE.json", {"task": row, "attempt": attempt.name,
                                               "files": {n: sha256_file(attempt / n) for n in OUTPUTS}})
        except Exception as error:
            dump_json(attempt / "FAILED.json", {"error": repr(error), "task": row})
            raise
        finally:
            (attempt / "RUNNING.json").unlink(missing_ok=True)
