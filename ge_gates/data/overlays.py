"""Fold-scoped access_C and es_E overlays for the three gated architectures.

Resolves configs/feature_maps/fold_feature_map.yaml and loads external arrays:
  {overlays}/access_C/{experiment}__{fold}/C.npy
  {overlays}/es_E/{encoder_id}/{species}/E.npy
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ge_gates.paths import CONFIGS, get_paths, resolve_path


@lru_cache(maxsize=1)
def load_fold_feature_map() -> dict[str, Any]:
    cfg = get_paths()
    override = resolve_path(cfg.get("fold_feature_map"))
    path = override or (CONFIGS / "feature_maps" / "fold_feature_map.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Missing fold feature map: {path}")
    return yaml.safe_load(path.read_text()) or {}


def overlays_root() -> Path:
    cfg = get_paths()
    p = resolve_path(cfg.get("feature_overlays"))
    if p is None:
        # default beside feature_store
        fs = resolve_path(cfg.get("feature_store"))
        if fs is None:
            raise FileNotFoundError("feature_overlays / feature_store not configured in paths.yaml")
        p = fs.parent / "feature_overlays"
    return p


def overlay_access_dir(experiment: str, fold: str) -> Path:
    return overlays_root() / "access_C" / f"{experiment}__{fold}"


def overlay_es_dir(encoder_id: str, species: str) -> Path:
    return overlays_root() / "es_E" / encoder_id / species


def list_encoder_ids() -> list[str]:
    return list(load_fold_feature_map().get("encoders") or [])


def fold_spec(experiment: str, fold: str) -> dict[str, Any]:
    for item in load_fold_feature_map().get("folds") or []:
        if item["experiment"] == experiment and item["fold"] == fold:
            return dict(item)
    raise KeyError(f"No fold feature map entry for {experiment}/{fold}")


def has_fold_overlays(experiment: str, fold: str) -> bool:
    try:
        fold_spec(experiment, fold)
    except KeyError:
        return False
    return True


def _resolve_access_ckpt_dir(access_model_id: str) -> Path:
    cfg = get_paths()
    root = resolve_path((cfg.get("extraction") or {}).get("access_adapters")) or (
        overlays_root().parent / "access_adapters"
    )
    # Prefer public id; also accept alias folder names present on disk
    aliases = load_fold_feature_map().get("access_model_aliases") or {}
    inv = {v: k for k, v in aliases.items()}
    candidates = [root / access_model_id]
    if access_model_id in inv:
        candidates.append(root / inv[access_model_id])
    for legacy, public in aliases.items():
        if public == access_model_id:
            candidates.append(root / legacy)
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def access_checkpoint_paths(access_model_id: str) -> dict[str, Path]:
    d = _resolve_access_ckpt_dir(access_model_id)
    ckpt = d / "access_adapter_best.pt"
    scalers = d / "scalers_and_cuts.npz"
    return {"dir": d, "ckpt": ckpt, "scalers": scalers}


def load_access_C(experiment: str, fold: str) -> tuple[np.ndarray, dict[str, Any]]:
    d = overlay_access_dir(experiment, fold)
    c_path = d / "C.npy"
    man_path = d / "manifest.json"
    if not c_path.is_file():
        raise FileNotFoundError(
            f"Missing access_C overlay for {experiment}/{fold}: {d / 'C.npy'}. "
            "Run extraction chrombert access encode stage first."
        )
    C = np.asarray(np.load(c_path), dtype=np.float32)
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    if C.ndim != 2 or C.shape[1] != 768:
        raise RuntimeError(f"Bad access_C shape {C.shape} at {c_path}")
    if not np.isfinite(C).all():
        raise RuntimeError(f"Non-finite access_C at {c_path}")
    return C, man


def load_es_E(encoder_id: str, species: str) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    d = overlay_es_dir(encoder_id, species)
    e_path = d / "E.npy"
    align_path = d / "row_alignment.parquet"
    man_path = d / "manifest.json"
    if not e_path.is_file():
        raise FileNotFoundError(
            f"Missing es_E overlay for {encoder_id}/{species}: {d / 'E.npy'}. "
            "Run extraction mixhic E-S extract stage first."
        )
    E = np.asarray(np.load(e_path), dtype=np.float32)
    align = pd.read_parquet(align_path) if align_path.is_file() else None
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    if E.ndim != 2 or E.shape[1] != 1024:
        raise RuntimeError(f"Bad es_E shape {E.shape} at {e_path}")
    if not np.isfinite(E).all():
        raise RuntimeError(f"Non-finite es_E at {e_path}")
    return E, align, man


def align_es_E_to_meta(meta: pd.DataFrame, encoder_id: str) -> np.ndarray:
    """Map encoder embeddings onto an arbitrary meta row order (supports cross-species)."""
    n = len(meta)
    out = np.full((n, 1024), np.nan, dtype=np.float32)
    use_locus = "locus_id" in meta.columns and meta["locus_id"].notna().any()
    key_col = "locus_id" if use_locus else "chromosome"
    bios_all = meta["biosample"].astype(str).to_numpy()
    gene_all = meta["gene_id"].astype(str).to_numpy()
    key3_all = meta[key_col].astype(str).to_numpy()
    species_col = "species" if "species" in meta.columns else None
    if species_col is None:
        # same-species store meta: infer from fold later — group as single species via caller
        raise ValueError("align_es_E_to_meta requires a species column on meta")
    for species, idx in meta.groupby(species_col, sort=False).groups.items():
        E, al, _ = load_es_E(encoder_id, str(species))
        if al is None:
            # assume store order
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            if len(E) < len(idx_arr):
                raise RuntimeError(f"es_E {encoder_id}/{species} shorter than meta subset")
            # Use row index when available
            if "row" in meta.columns:
                rows = meta.loc[idx_arr, "row"].to_numpy(np.int64)
                out[idx_arr] = E[rows]
            else:
                out[idx_arr] = E[np.arange(len(idx_arr))]
            continue
        al_keys = zip(
            al["biosample"].astype(str).tolist(),
            al["gene_id"].astype(str).tolist(),
            al[key_col].astype(str).tolist(),
        )
        key_to_i = {k: pos for pos, k in enumerate(al_keys)}
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        src_pos = np.fromiter(
            (key_to_i[(bios_all[i], gene_all[i], key3_all[i])] for i in idx_arr),
            dtype=np.int64,
            count=len(idx_arr),
        )
        out[idx_arr] = E[src_pos]
    if not np.isfinite(out).all():
        raise RuntimeError(f"Non-finite es_E after alignment for encoder={encoder_id}")
    return out


def apply_fold_overlays(fd, experiment: str, fold: str) -> dict[str, Any]:
    """Replace fd._store C and E with fold-scoped overlays. Mutates fd.

    Same-species: C and E match store length.
    Cross-species: access_C is source-species length then projected onto target rows
    via xspecies_anchor_biosample; E is native per-species then concatenated.
    """
    spec = fold_spec(experiment, fold)
    enc = spec["e_encoder_id"]
    access_id = spec["access_model_id"]
    audit: dict[str, Any] = {
        "access_model_id": access_id,
        "e_encoder_id": enc,
        "overlays_applied": True,
    }

    C_src, c_man = load_access_C(experiment, fold)
    audit["access_C_manifest"] = {k: c_man.get(k) for k in ("access_model_id", "species", "n_rows", "n_blocked_uids") if k in c_man}

    if not fd.cross_species:
        if C_src.shape != fd._store["C"].shape:
            raise RuntimeError(f"access_C shape {C_src.shape} != store C {fd._store['C'].shape}")
        # Cell-specificity check when ≥2 biosamples present
        bios = sorted(set(fd.meta["biosample"].astype(str)))
        if len(bios) >= 2:
            b0 = C_src[(fd.meta["biosample"].astype(str) == bios[0]).to_numpy()]
            b1 = C_src[(fd.meta["biosample"].astype(str) == bios[1]).to_numpy()]
            if np.allclose(b0, b1, atol=1e-4):
                raise RuntimeError("access_C unexpectedly identical across biosamples")
            audit["access_C_differs_across_biosamples"] = True
        fd._store["C"] = C_src

        meta = fd.meta.copy()
        if "species" not in meta.columns:
            meta["species"] = fd.species
        E = align_es_E_to_meta(meta, enc)
        if E.shape != fd._store["E"].shape:
            raise RuntimeError(f"es_E shape {E.shape} != store E {fd._store['E'].shape}")
        fd._store["E"] = E
    else:
        S = fd.exp["species_train"]
        T = fd.exp["species_eval"]
        import ge_gates.data.store as store

        src_meta = store.load(S, need=())["meta"]
        n_src = len(src_meta)
        if C_src.shape != (n_src, 768):
            raise RuntimeError(f"cross-species access_C expected {(n_src, 768)}, got {C_src.shape}")

        anchor = spec.get("xspecies_anchor_biosample")
        if not anchor:
            raise RuntimeError(f"{experiment}/{fold} missing xspecies_anchor_biosample")
        if anchor != fd.fold["train_biosamples"][0]:
            raise RuntimeError(
                f"Anchor {anchor} != train_biosamples[0] {fd.fold['train_biosamples'][0]}"
            )

        src_bios = sorted(set(src_meta["biosample"].astype(str)))
        b0 = C_src[(src_meta["biosample"].astype(str) == src_bios[0]).to_numpy()]
        b1 = C_src[(src_meta["biosample"].astype(str) == src_bios[1]).to_numpy()]
        if np.allclose(b0, b1, atol=1e-4):
            raise RuntimeError("Cross-species source access_C unexpectedly cell-invariant")

        src_anchor_df = src_meta[src_meta["biosample"].astype(str) == anchor].copy()
        src_anchor_df["uid"] = src_anchor_df["gene_id"].astype(str).str.split(".").str[0]
        anchor_row_of = dict(zip(src_anchor_df["uid"], src_anchor_df["row"].astype(int)))

        orth_col = f"{S}_ortholog_gene"
        t_rows = np.arange(n_src, len(fd.meta), dtype=np.int64)
        t_uids = fd.meta.iloc[t_rows][orth_col].astype(str).tolist()
        anchor_rows = np.array([anchor_row_of[u] for u in t_uids], dtype=np.int64)

        C_meta = np.concatenate([C_src, C_src[anchor_rows]], axis=0).astype(np.float32)
        if not np.array_equal(C_meta[t_rows], C_src[anchor_rows]):
            raise RuntimeError("Target C projection mismatch vs source anchor rows")
        fd._store["C"] = C_meta
        audit.update(
            {
                "source_anchor_biosample": anchor,
                "n_target_rows_projected": int(len(t_rows)),
                "n_blocked_ortholog_uids": int(c_man.get("n_blocked_uids", 0)),
                "source_access_C_differs_across_biosamples": True,
                "target_C_matches_source_anchor_ortholog": True,
            }
        )

        # E: native per species, concatenated like H_center
        E_src, _, _ = load_es_E(enc, S)
        E_tgt, _, _ = load_es_E(enc, T)
        # fd._store["E"] was built as concat(src, tgt[t_sel]); rebuild via gene/biosample keys
        meta = fd.meta.copy()
        E_meta = align_es_E_to_meta(meta, enc)
        fd._store["E"] = E_meta

    fd._scaled.clear()
    for k in ("C", "E"):
        fd.scaler_stats.pop(k, None)

    fd.audit["feature_overlays"] = audit
    if fd.cross_species:
        fd.audit["source_access_C_differs_across_biosamples"] = True
        fd.audit["target_C_matches_source_anchor_ortholog"] = True
    return audit
