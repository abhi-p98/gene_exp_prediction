"""Fold-safe AccessAdapter training and encoding helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from extraction.chrombert.access_adapter import AccessAdapter, compute_losses
from ge_gates.data.overlays import access_checkpoint_paths, fold_spec, load_fold_feature_map, overlay_access_dir
from ge_gates.paths import feature_store_root, orthologs_path


FEATURE_NAMES = [
    "core_250bp",
    "core_500bp",
    "cb_1kb_mean",
    "cb_1kb_submax",
    "up_1kb",
    "dn_1kb",
    "prox_4kb",
    "ctx_10kb",
]

C_INPUT_STANDARDISATION = "sklearn_float32_inplace"


def _trusted_npz_roots() -> list[Path]:
    """Configured local roots where legacy object-dtype BW NPZs may be loaded."""
    roots: list[Path] = []
    try:
        from extraction.config import access_paths, work_dir

        roots.append(Path(access_paths()["bw_features"]).resolve())
        roots.append(Path(work_dir()).resolve())
    except Exception:
        pass
    try:
        roots.append(Path(feature_store_root()).resolve())
    except Exception:
        pass
    return roots


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _npz_needs_pickle(path: Path) -> bool:
    """True if any array in the NPZ is object-dtype (requires allow_pickle to read)."""
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            try:
                _ = z[key]
            except ValueError as e:
                msg = str(e)
                if "Object arrays" in msg or "allow_pickle" in msg:
                    return True
                raise
    return False


def load_bw_npz(path: Path | str) -> np.lib.npyio.NpzFile:
    """Load BW feature NPZ without pickle when possible.

    New extracts write fixed-width unicode strings (no pickle). Legacy object-dtype
    string columns require ``allow_pickle=True``; that path is allowed only for files
    under configured local roots (bw_features / work_dir / feature_store).
    """
    path = Path(path)
    if not _npz_needs_pickle(path):
        return np.load(path, allow_pickle=False)
    if not any(_is_under(path, root) for root in _trusted_npz_roots()):
        raise ValueError(
            f"Refusing pickle load of untrusted BW NPZ: {path}. "
            "Re-run extract_bw_features (unicode arrays) or place the file under "
            "configured bw_features / work_dir / feature_store."
        )
    return np.load(path, allow_pickle=True)


def fit_5level_cuts(signal_fit: np.ndarray) -> dict[str, Any]:
    s = np.asarray(signal_fit, dtype=np.float64)
    thr = float(np.percentile(s, 10))
    if thr <= 1e-12:
        pos = s[s > 1e-12]
        if len(pos) >= 4:
            q25, q50, q75 = [float(x) for x in np.percentile(pos, [25.0, 50.0, 75.0])]
        else:
            q25 = q50 = q75 = 1e-12
        return {"mode": "zero_inflated", "p10": 1e-12, "q25": q25, "q50": q50, "q75": q75}
    b = s >= thr
    nb = s[~b]
    nb_cut = float(np.median(nb)) if len(nb) else thr
    bvals = s[b]
    t33, t66 = [float(x) for x in np.percentile(bvals, [100 / 3, 200 / 3])] if len(bvals) >= 3 else [thr, thr]
    return {"mode": "star", "p10": thr, "nb_med": nb_cut, "t33": t33, "t66": t66}


def apply_5level_cuts(signal: np.ndarray, cuts: dict[str, Any]) -> np.ndarray:
    s = np.asarray(signal, dtype=np.float64)
    levels = np.zeros(len(s), dtype=np.int64)
    if cuts.get("mode") == "zero_inflated":
        pos = s > cuts["p10"]
        levels[pos & (s <= cuts["q25"])] = 1
        levels[pos & (s > cuts["q25"]) & (s <= cuts["q50"])] = 2
        levels[pos & (s > cuts["q50"]) & (s <= cuts["q75"])] = 3
        levels[pos & (s > cuts["q75"])] = 4
        return levels
    b = s >= cuts["p10"]
    levels[~b & (s <= cuts["nb_med"])] = 0
    levels[~b & (s > cuts["nb_med"])] = 1
    levels[b & (s <= cuts["t33"])] = 2
    levels[b & (s > cuts["t33"]) & (s <= cuts["t66"])] = 3
    levels[b & (s > cuts["t66"])] = 4
    return levels


def blocked_ortholog_uids(source_species: str, target_species: str) -> set[str]:
    fmap = load_fold_feature_map()
    splits = fmap["splits"]
    orth = pd.read_csv(orthologs_path(), sep="\t")
    orth = orth[orth["orthology_type"] == "ortholog_one2one"]
    src_meta = pd.read_parquet(feature_store_root() / source_species / "meta.parquet")
    tgt_meta = pd.read_parquet(feature_store_root() / target_species / "meta.parquet")
    src_uids = set(src_meta["gene_id"].astype(str).str.split(".").str[0])
    tgt_uids = set(tgt_meta["gene_id"].astype(str).str.split(".").str[0])
    pairs = orth[orth[f"{source_species}_gene"].isin(src_uids) & orth[f"{target_species}_gene"].isin(tgt_uids)]
    t2s = dict(zip(pairs[f"{target_species}_gene"], pairs[f"{source_species}_gene"]))
    final_chroms = set(splits[target_species]["final"])
    tgt_final = (
        tgt_meta[tgt_meta["chromosome"].astype(str).isin(final_chroms)]["gene_id"]
        .astype(str)
        .str.split(".")
        .str[0]
        .unique()
    )
    return {t2s[g] for g in tgt_final if g in t2s}


def prepare_access_inputs(
    *,
    species: str,
    fit_biosamples: list[str],
    val_chroms: list[str],
    bw_path: Path,
    ortholog_block_target: str | None = None,
    min_fit_rows: int = 1000,
    min_val_rows: int = 200,
) -> dict[str, Any]:
    fmap = load_fold_feature_map()
    store_dir = feature_store_root() / species
    meta = pd.read_parquet(store_dir / "meta.parquet")
    C_orig = np.asarray(np.load(store_dir / "C.npy"), dtype=np.float32)
    bw = load_bw_npz(bw_path)
    assert (bw["gene_id"].astype(str) == meta["gene_id"].astype(str).to_numpy()).all()
    assert (bw["biosample"].astype(str) == meta["biosample"].astype(str).to_numpy()).all()
    assert (bw["chromosome"].astype(str) == meta["chromosome"].astype(str).to_numpy()).all()

    train_chroms = set(fmap["splits"][species]["train"])
    val_c_set = set(val_chroms)
    assert val_c_set.issubset(train_chroms)
    fit_c_set = train_chroms - val_c_set
    forbidden_c_set = (
        set(fmap["splits"][species]["validation"])
        | set(fmap["splits"][species]["development"])
        | set(fmap["splits"][species]["final"])
    )
    assert fit_c_set.isdisjoint(forbidden_c_set) and val_c_set.isdisjoint(forbidden_c_set)

    bios = meta["biosample"].astype(str).to_numpy()
    chrom = meta["chromosome"].astype(str).to_numpy()
    uids = meta["gene_id"].astype(str).str.split(".").str[0].to_numpy()

    in_fit_bio = np.isin(bios, fit_biosamples)
    blocked: set[str] = set()
    if ortholog_block_target:
        blocked = blocked_ortholog_uids(species, ortholog_block_target)
    not_blocked = ~np.isin(uids, list(blocked)) if blocked else np.ones(len(meta), dtype=bool)

    fit_mask = in_fit_bio & np.isin(chrom, list(fit_c_set)) & not_blocked
    val_mask = in_fit_bio & np.isin(chrom, list(val_c_set)) & not_blocked
    forbidden_mask = np.isin(chrom, list(forbidden_c_set))

    assert fit_mask.sum() > min_fit_rows and val_mask.sum() > min_val_rows, (
        f"fit={int(fit_mask.sum())} (need >{min_fit_rows}), val={int(val_mask.sum())} (need >{min_val_rows})"
    )
    assert not (fit_mask & val_mask).any()
    assert not (fit_mask & forbidden_mask).any()
    assert not (val_mask & forbidden_mask).any()

    raw_a = np.asarray(bw["atac"], dtype=np.float32)
    raw_d = np.asarray(bw["dnase"], dtype=np.float32)
    log_a = np.log1p(np.maximum(raw_a, 0.0))
    log_d = np.log1p(np.maximum(raw_d, 0.0))

    sc_a = StandardScaler().fit(log_a[fit_mask])
    sc_d = StandardScaler().fit(log_d[fit_mask])
    x_atac = sc_a.transform(log_a).astype(np.float32)
    x_dnase = sc_d.transform(log_d).astype(np.float32)

    cuts_a = fit_5level_cuts(raw_a[fit_mask, 2])
    cuts_d = fit_5level_cuts(raw_d[fit_mask, 2])
    y_atac = apply_5level_cuts(raw_a[:, 2], cuts_a)
    y_dnase = apply_5level_cuts(raw_d[:, 2], cuts_d)
    c_atac = x_atac[:, 2].astype(np.float32)
    c_dnase = x_dnase[:, 2].astype(np.float32)

    return {
        "meta": meta,
        "C_orig": C_orig,
        "x_atac": x_atac,
        "x_dnase": x_dnase,
        "y_atac": y_atac,
        "y_dnase": y_dnase,
        "c_atac": c_atac,
        "c_dnase": c_dnase,
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "forbidden_mask": forbidden_mask,
        "scaler_atac_mean": sc_a.mean_,
        "scaler_atac_scale": sc_a.scale_,
        "scaler_dnase_mean": sc_d.mean_,
        "scaler_dnase_scale": sc_d.scale_,
        "cuts_atac": cuts_a,
        "cuts_dnase": cuts_d,
        "n_blocked_uids": len(blocked),
    }


def train_and_eval_access_adapter(
    prep: dict[str, Any],
    *,
    out_dir: Path,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    geom_weight: float = 0.25,
    cont_weight: float = 0.1,
    seed: int = 42,
    device: torch.device,
    max_steps: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    fit = prep["fit_mask"]
    val = prep["val_mask"]
    C_orig = prep["C_orig"]
    xa, xd = prep["x_atac"], prep["x_dnase"]
    ya, yd = prep["y_atac"], prep["y_dnase"]
    ca, cd = prep["c_atac"], prep["c_dnase"]

    def make_loader(mask: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(C_orig[mask]),
            torch.from_numpy(xa[mask]),
            torch.from_numpy(xd[mask]),
            torch.from_numpy(ya[mask]),
            torch.from_numpy(yd[mask]),
            torch.from_numpy(ca[mask]),
            torch.from_numpy(cd[mask]),
        )
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)

    fit_loader = make_loader(fit, True)
    val_loader = make_loader(val, False)
    # Smoke: optionally truncate fit set so a couple of steps finish quickly
    if max_steps is not None and max_steps > 0:
        epochs = max(1, min(epochs, max_steps))

    model = AccessAdapter(in_dim=xa.shape[1], dim=768, n_heads=4, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        sums = {
            "both": 0.0,
            "cross_atac": 0.0,
            "cross_dnase": 0.0,
            "acc_both_a": 0.0,
            "acc_both_d": 0.0,
            "acc_ca": 0.0,
            "acc_cd": 0.0,
            "n": 0,
        }
        for g_b, a_b, d_b, ya_b, yd_b, ca_b, cd_b in val_loader:
            g_b, a_b, d_b = g_b.to(device), a_b.to(device), d_b.to(device)
            ya_b, yd_b, ca_b, cd_b = ya_b.to(device), yd_b.to(device), ca_b.to(device), cd_b.to(device)
            lb, l_b = compute_losses(
                model, g_b, a_b, d_b, ya_b, yd_b, ca_b, cd_b, mode="both", cont_weight=cont_weight, geom_weight=0.0
            )
            lca, l_ca = compute_losses(
                model, g_b, None, d_b, ya_b, yd_b, ca_b, cd_b, mode="cross_atac", cont_weight=cont_weight, geom_weight=0.0
            )
            lcd, l_cd = compute_losses(
                model, g_b, a_b, None, ya_b, yd_b, ca_b, cd_b, mode="cross_dnase", cont_weight=cont_weight, geom_weight=0.0
            )
            bs = g_b.size(0)
            sums["both"] += float(lb) * bs
            sums["cross_atac"] += float(lca) * bs
            sums["cross_dnase"] += float(lcd) * bs
            sums["acc_both_a"] += l_b["acc_atac"] * bs
            sums["acc_both_d"] += l_b["acc_dnase"] * bs
            sums["acc_ca"] += l_ca["acc_atac"] * bs
            sums["acc_cd"] += l_cd["acc_dnase"] * bs
            sums["n"] += bs
        n = max(sums["n"], 1)
        out = {k: v / n for k, v in sums.items() if k != "n"}
        out["val_score"] = 0.5 * (out["cross_atac"] + out["cross_dnase"]) + 0.5 * out["both"]
        return out

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    patience, bad = 8, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_sum, n_seen = 0.0, 0
        steps_this_epoch = 0
        for g_b, a_b, d_b, ya_b, yd_b, ca_b, cd_b in fit_loader:
            g_b, a_b, d_b = g_b.to(device), a_b.to(device), d_b.to(device)
            ya_b, yd_b, ca_b, cd_b = ya_b.to(device), yd_b.to(device), ca_b.to(device), cd_b.to(device)
            opt.zero_grad(set_to_none=True)
            l1, _ = compute_losses(
                model, g_b, a_b, d_b, ya_b, yd_b, ca_b, cd_b, mode="both", cont_weight=cont_weight, geom_weight=geom_weight
            )
            l2, _ = compute_losses(
                model, g_b, None, d_b, ya_b, yd_b, ca_b, cd_b, mode="cross_atac", cont_weight=cont_weight, geom_weight=geom_weight
            )
            l3, _ = compute_losses(
                model, g_b, a_b, None, ya_b, yd_b, ca_b, cd_b, mode="cross_dnase", cont_weight=cont_weight, geom_weight=geom_weight
            )
            loss = l1 + l2 + l3
            loss.backward()
            opt.step()
            tr_sum += float(loss.detach()) * g_b.size(0)
            n_seen += g_b.size(0)
            steps_this_epoch += 1
            if max_steps is not None and steps_this_epoch >= max_steps:
                break

        vm = eval_val()
        vm["epoch"] = epoch
        vm["train_loss"] = tr_sum / max(n_seen, 1)
        vm["gate_tanh"] = float(torch.tanh(model.core.gate).detach().cpu())
        history.append(vm)
        if vm["val_score"] < best_val - 1e-4:
            best_val = vm["val_score"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / "access_adapter_best.pt"
    torch.save(
        {
            "model_state": best_state,
            "best_epoch": best_epoch,
            "best_val_score": best_val,
            "n_params": n_params,
            "in_dim": int(xa.shape[1]),
            "geom_weight": geom_weight,
            "cont_weight": cont_weight,
            "seed": seed,
        },
        ckpt_path,
    )
    np.savez(
        out_dir / "scalers_and_cuts.npz",
        scaler_atac_mean=prep["scaler_atac_mean"],
        scaler_atac_scale=prep["scaler_atac_scale"],
        scaler_dnase_mean=prep["scaler_dnase_mean"],
        scaler_dnase_scale=prep["scaler_dnase_scale"],
        cuts_atac=json.dumps(prep["cuts_atac"]),
        cuts_dnase=json.dumps(prep["cuts_dnase"]),
    )
    return {
        "model": model,
        "ckpt_path": ckpt_path,
        "best_epoch": best_epoch,
        "best_val_score": best_val,
        "gate_tanh": float(torch.tanh(model.core.gate).detach().cpu()),
        "history": history,
        "n_params": n_params,
    }


def scale_bw_float32_inplace(raw_a: np.ndarray, raw_d: np.ndarray, scaler_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 in-place StandardScaler transform used at encode time."""
    sc = np.load(scaler_path)
    log_a = np.log1p(np.maximum(np.asarray(raw_a, dtype=np.float32), 0.0))
    log_d = np.log1p(np.maximum(np.asarray(raw_d, dtype=np.float32), 0.0))
    x_atac = log_a.copy()
    x_atac -= sc["scaler_atac_mean"]
    x_atac /= sc["scaler_atac_scale"]
    x_dnase = log_d.copy()
    x_dnase -= sc["scaler_dnase_mean"]
    x_dnase /= sc["scaler_dnase_scale"]
    return x_atac.astype(np.float32), x_dnase.astype(np.float32)


@torch.no_grad()
def encode_access_C(
    *,
    access_model_id: str,
    species: str,
    bw_path: Path,
    batch_size: int = 2048,
    device: torch.device | str | None = None,
) -> np.ndarray:
    paths = access_checkpoint_paths(access_model_id)
    if not paths["ckpt"].is_file():
        raise FileNotFoundError(paths["ckpt"])
    if not paths["scalers"].is_file():
        raise FileNotFoundError(paths["scalers"])

    store_dir = feature_store_root() / species
    C_orig = np.asarray(np.load(store_dir / "C.npy"), dtype=np.float32)
    bw = load_bw_npz(bw_path)
    x_atac, x_dnase = scale_bw_float32_inplace(bw["atac"], bw["dnase"], paths["scalers"])

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    blob = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    model = AccessAdapter(in_dim=int(blob["in_dim"]), dim=768, n_heads=4, dropout=0.1)
    model.load_state_dict(blob["model_state"], strict=True)
    model.to(device).eval()

    n = len(C_orig)
    out = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        gb = torch.from_numpy(np.ascontiguousarray(C_orig[s:e])).to(device)
        ab = torch.from_numpy(np.ascontiguousarray(x_atac[s:e])).to(device)
        db = torch.from_numpy(np.ascontiguousarray(x_dnase[s:e])).to(device)
        out[s:e] = model(gb, ab, db).float().cpu().numpy()
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite access_C")
    if not (np.linalg.norm(out, axis=1) > 0).all():
        raise RuntimeError("Zero-norm access_C row")
    return out


def write_access_C_overlay(
    experiment: str,
    fold: str,
    *,
    C: np.ndarray,
    access_model_id: str,
    species: str,
    n_blocked_uids: int = 0,
    extra: dict[str, Any] | None = None,
) -> Path:
    d = overlay_access_dir(experiment, fold)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "C.npy", C)
    man = {
        "experiment": experiment,
        "fold": fold,
        "access_model_id": access_model_id,
        "species": species,
        "n_rows": int(C.shape[0]),
        "shape": list(C.shape),
        "n_blocked_uids": int(n_blocked_uids),
        "input_standardisation": C_INPUT_STANDARDISATION,
    }
    if extra:
        man.update(extra)
    (d / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return d
