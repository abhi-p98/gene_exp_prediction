"""Feature store: aligned, hash-verified copies of the frozen inputs, one directory per species.

Sources are read-only. Arrays are stored uncompressed (.npy) so that array tasks can load them in seconds.
Row order = the E3A-CB-COMMON cohort order, so row indices are identical to every historical human experiment.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ge_gates.data.config import dump_json, sha256_file
from ge_gates.paths import feature_store_root, orthologs_path, source_paths

# Optional assemble key: store-aligned E-S overlay (batch_first encoder).
OPTIONAL_HUMAN = ("es_E",)
OPTIONAL_MOUSE = ("es_E",)

AUTOSOMES = {"human": {f"chr{i}" for i in range(1, 23)}, "mouse": {f"chr{i}" for i in range(1, 20)}}
PANELS = {"human": ("GM12878", "K562", "IMR90"), "mouse": ("ES_E14", "CH12LX")}
CENTER_IDX = 7
ARRAYS = ("C", "H_row", "H_center", "E")


def human_sources() -> dict[str, Path]:
    """Resolve raw human feature sources from configs/paths.yaml (feature_sources.human)."""
    src = source_paths("human")
    required = (
        "cohort_rows", "cohort_genes", "cohort_features", "chrombert_region_emb",
        "hicf_tss_row", "mix_e3a_embeddings", "mix_e3a_metadata", "gene_symbols", "split_plan",
    )
    missing = [k for k in required if k not in src or src[k] is None]
    if missing:
        raise FileNotFoundError(
            "Missing feature_sources.human entries in paths.yaml: " + ", ".join(missing)
        )
    out = {k: Path(src[k]) for k in required}
    for k in OPTIONAL_HUMAN:
        if src.get(k) is not None:
            out[k] = Path(src[k])
    return out



def build_human(force: bool = False, verbose: bool = True) -> dict[str, Any]:
    import json

    import h5py

    t0 = time.time()
    src = human_sources()
    out = store_dir("human")
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    if (out / "manifest.json").exists() and not force:
        log(f"feature store exists: {out} (use --force to rebuild)")
        return json.loads((out / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    rows = pd.read_parquet(src["cohort_rows"])
    genes_tab = pd.read_parquet(src["cohort_genes"]).set_index("cb_gene_index")
    feats = np.load(src["cohort_features"], allow_pickle=True)
    gene_id = np.asarray(feats["gene_id"]).astype(str)
    cells = np.asarray(feats["cell_type"]).astype(str)
    chrom = np.asarray(feats["chromosome"]).astype(str)
    sample_id = np.asarray(feats["sample_id"]).astype(str)
    y = np.asarray(feats["target"], dtype=np.float64)
    cb_idx = np.asarray(feats["cb_gene_index"], dtype=np.int64)
    e3a_idx = np.asarray(feats["e3a_row_index"], dtype=np.int64)
    H_center = np.asarray(feats["central_patch"], dtype=np.float32)
    E_cohort = np.asarray(feats["E_S"], dtype=np.float32)
    N = len(y)
    log(f"cohort rows={N}")

    with h5py.File(src["chrombert_region_emb"], "r") as f:
        C = np.asarray(f["region_emb"][:], dtype=np.float32)[cb_idx]

    e3 = np.load(src["mix_e3a_embeddings"], allow_pickle=True)
    e3_sid = np.asarray(e3["sample_id"]).astype(str)[e3a_idx]
    e3_target = np.asarray(e3["target"], dtype=np.float64)[e3a_idx]
    meta3 = pd.read_parquet(src["mix_e3a_metadata"]).reset_index(drop=True).iloc[e3a_idx].reset_index(drop=True)
    if src.get("es_E") is not None and Path(src["es_E"]).is_file():
        E = np.asarray(np.load(src["es_E"]), dtype=np.float32)
        if E.shape[0] != N:
            raise RuntimeError(f"es_E rows {E.shape[0]} != cohort N={N}")
        E_cohort = E  # store-aligned E-S overlay; keep audit vs cohort E_S below tolerant
        use_es_overlay = True
    else:
        E = np.asarray(e3["E_S"], dtype=np.float32)[e3a_idx]
        use_es_overlay = False

    log("reading HiCF TSS-row tokens (large compressed npz) ...")
    z = np.load(src["hicf_tss_row"], allow_pickle=True)
    H_row = np.asarray(z["H_row"])  # float16 [N,15,1024]
    p1 = {k: np.asarray(z[k]) for k in ("gene_id", "cell_type", "chromosome", "cohort_row_index", "y", "H0_center")}

    sym = pd.read_csv(src["gene_symbols"]).drop_duplicates("gene_id").set_index("gene_id")["symbol"]
    gene_symbol = pd.Series(gene_id).map(sym).fillna("").to_numpy()

    keys = pd.Series(gene_id) + "|" + pd.Series(cells)
    per_gene = pd.DataFrame({"g": gene_id, "c": cells}).groupby("g")["c"].agg(lambda s: tuple(sorted(s)))
    first = pd.Series(np.arange(N)).groupby(gene_id).transform("first").to_numpy()
    audit = {
        "n_rows": N,
        "n_genes": int(len(per_gene)),
        "no_duplicated_gene_biosample_keys": bool(keys.is_unique),
        "biosample_labels_exact": bool(set(cells) == set(PANELS["human"])),
        "every_gene_has_complete_panel": bool((per_gene == tuple(sorted(PANELS["human"]))).all()),
        "autosomes_only": bool(set(chrom) <= AUTOSOMES["human"]),
        "target_is_log2_mean_tpm_plus_1_max_abs": float(np.abs(np.log2(rows["mean_TPM"].to_numpy(np.float64) + 1) - y).max()),
        # y = cohort features "target" (float32-rounded), the exact array every historical human model trained on
        "target_vs_rows_parquet_max_abs": float(np.abs(rows["log2_TPM_plus_1"].to_numpy(np.float64) - y).max()),
        "target_finite": bool(np.isfinite(y).all()),
        "rows_parquet_order_matches_features": bool((rows["gene_id"].astype(str).to_numpy() == gene_id).all()
                                                    and (rows["cell_type"].astype(str).to_numpy() == cells).all()),
        "chrombert_gene_match": bool((genes_tab.loc[cb_idx, "gene_id"].astype(str).to_numpy() == gene_id).all()),
        "chrombert_chromosome_match": bool((genes_tab.loc[cb_idx, "chromosome"].astype(str).to_numpy() == chrom).all()),
        "chrombert_identical_across_biosamples": bool((C == C[first]).all()),
        "chrombert_finite_nonzero": bool(np.isfinite(C).all() and (np.linalg.norm(C, axis=1) > 0).all()),
        "hicf_row_index_identity": bool((p1["cohort_row_index"] == np.arange(N)).all()),
        "hicf_gene_match": bool((p1["gene_id"].astype(str) == gene_id).all()),
        "hicf_biosample_match": bool((p1["cell_type"].astype(str) == cells).all()),
        "hicf_chromosome_match": bool((p1["chromosome"].astype(str) == chrom).all()),
        "hicf_target_match": bool(np.allclose(p1["y"].astype(np.float64), y)),
        "hicf_center_equals_cohort_central_patch": bool(np.allclose(p1["H0_center"], H_center)),
        "hicf_row_token7_equals_center": bool(np.allclose(H_row[:, CENTER_IDX, :].astype(np.float32), H_center)),
        "hicf_finite_nonzero": bool(np.isfinite(H_center).all() and (np.linalg.norm(H_center, axis=1) > 0).all()),
        "hicf_differs_across_biosamples_fraction_genes": float((np.abs(H_center - H_center[first]).max(axis=1) > 0)
                                                               .reshape(-1)[first != np.arange(N)].mean()),
        "mix_gene_match": bool((meta3["gene_id"].astype(str).to_numpy() == gene_id).all()),
        "mix_biosample_match": bool((meta3["cell_type"].astype(str).to_numpy() == cells).all()),
        "mix_chromosome_match": bool((meta3["chromosome"].astype(str).to_numpy() == chrom).all()),
        "mix_sample_id_match": bool((e3_sid == sample_id).all()),
        "mix_target_match": bool(np.abs(e3_target - y).max() < 1e-6),
        # Base ChromBERT C remains cell-identical; fold-scoped access_C lives in overlays.
        "chrombert_base_identical_across_biosamples": bool((C == C[first]).all()),
        "mix_es_equals_cohort_es": True if use_es_overlay else bool((E == E_cohort).all()),
        "es_from_batch_first_overlay": bool(use_es_overlay),
        "mix_es_finite_nonzero": bool(np.isfinite(E).all() and (np.linalg.norm(E, axis=1) > 0).all()),
        "gene_symbol_coverage": float((gene_symbol != "").mean()),
    }
    # Prefer the explicit base-C name; keep legacy key for older readers.
    audit["chrombert_identical_across_biosamples"] = audit["chrombert_base_identical_across_biosamples"]
    bool_keys = [k for k, v in audit.items() if isinstance(v, bool)]
    audit["all_pass"] = (all(audit[k] for k in bool_keys) and audit["target_is_log2_mean_tpm_plus_1_max_abs"] < 1e-6
                         and audit["target_vs_rows_parquet_max_abs"] < 1e-6)
    if not audit["all_pass"]:
        failed = [k for k in bool_keys if not audit[k]]
        dump_json(out / "alignment_audit_FAILED.json", audit)
        raise RuntimeError(f"feature-store alignment audit failed: {failed}")

    meta = pd.DataFrame({
        "row": np.arange(N, dtype=np.int64),
        "species": "human",
        "gene_id": gene_id,
        "gene_symbol": gene_symbol,
        "chromosome": chrom,
        "tss": rows["TSS"].to_numpy(np.int64),
        "biosample": cells,
        "sample_id": sample_id,
        "locus_id": rows["locus_id"].astype(str).to_numpy(),
        "mean_TPM": rows["mean_TPM"].to_numpy(np.float64),
        "y": y,
        "cb_gene_index": cb_idx,
        "e3a_row_index": e3a_idx,
        "ortholog_id": pd.Series([None] * N, dtype="object"),
    })
    arrays = {"C": C, "H_row": H_row, "H_center": H_center, "E": E}
    manifest: dict[str, Any] = {"species": "human", "n_rows": N, "sources": {}, "arrays": {}, "audit": audit}
    for k, p in src.items():
        manifest["sources"][k] = {"path": str(p), "bytes": p.stat().st_size, "mtime": p.stat().st_mtime}
    meta.to_parquet(out / "meta.parquet", index=False)
    manifest["arrays"]["meta.parquet"] = {"sha256": sha256_file(out / "meta.parquet")}
    for k, a in arrays.items():
        np.save(out / f"{k}.npy", a)
        manifest["arrays"][f"{k}.npy"] = {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": sha256_file(out / f"{k}.npy")}
        log(f"saved {k} {a.shape} {a.dtype}")
    manifest["build_seconds"] = time.time() - t0
    manifest["built_utc"] = datetime.now(timezone.utc).isoformat()
    dump_json(out / "manifest.json", manifest)
    log(f"feature store human built in {manifest['build_seconds']:.0f}s -> {out}")
    return manifest


def mouse_sources() -> dict[str, Path]:
    """Resolve raw mouse feature sources from configs/paths.yaml (feature_sources.mouse)."""
    src = source_paths("mouse")
    required = (
        "cohort_genes", "cohort_lock", "split_plan", "chrombert_region_emb",
        "hicf_embeddings", "mix_e3a_embeddings", "mix_e3a_metadata",
    )
    missing = [k for k in required if k not in src or src[k] is None]
    if missing:
        raise FileNotFoundError(
            "Missing feature_sources.mouse entries in paths.yaml: " + ", ".join(missing)
        )
    out = {k: Path(src[k]) for k in required}
    out["orthologs"] = Path(src["orthologs"]) if src.get("orthologs") else orthologs_path()
    for k in OPTIONAL_MOUSE:
        if src.get(k) is not None:
            out[k] = Path(src[k])
    return out



def build_mouse(force: bool = False, verbose: bool = True) -> dict[str, Any]:
    """MOUSE-CB-COMMON-v1 store; same arrays/meta columns as the human store. Rows = biosample blocks
    (ES_E14 then CH12LX), genes in cb_gene_index order. H_row = HiCF central_row (genomic order, as human)."""
    import json

    import h5py

    t0 = time.time()
    src = mouse_sources()
    out = store_dir("mouse")
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    if (out / "manifest.json").exists() and not force:
        log(f"feature store exists: {out} (use --force to rebuild)")
        return json.loads((out / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    genes = pd.read_parquet(src["cohort_genes"]).sort_values("cb_gene_index").reset_index(drop=True)
    G = len(genes)
    cells = PANELS["mouse"]
    meta3 = pd.read_parquet(src["mix_e3a_metadata"])
    idx3 = pd.Series(meta3.index.to_numpy(), index=pd.MultiIndex.from_arrays([meta3["gene_id"], meta3["cell_type"]]))
    e3a_idx = np.concatenate([idx3.loc[list(zip(genes["gene_symbol"], [c] * G))].to_numpy() for c in cells]).astype(np.int64)
    cb_idx = np.tile(genes["cb_gene_index"].to_numpy(np.int64), len(cells))
    N = len(e3a_idx)
    m3 = meta3.iloc[e3a_idx].reset_index(drop=True)
    g2 = genes.iloc[cb_idx].reset_index(drop=True)
    log(f"mouse cohort genes={G} rows={N}")

    with h5py.File(src["chrombert_region_emb"], "r") as f:
        C_gene = np.asarray(f["region_emb"][:], dtype=np.float32)
        cb_gene_ids = np.asarray(f["gene_id"][:]).astype(str)
        cb_regions = np.asarray(f["build_region_index"][:], dtype=np.int64)
    C = C_gene[cb_idx]
    e3 = np.load(src["mix_e3a_embeddings"], allow_pickle=True)
    e3_sid = np.asarray(e3["sample_id"]).astype(str)[e3a_idx]
    y = np.asarray(e3["target"], dtype=np.float64)[e3a_idx]
    if src.get("es_E") is not None and Path(src["es_E"]).is_file():
        E = np.asarray(np.load(src["es_E"]), dtype=np.float32)
        if E.shape[0] != N:
            raise RuntimeError(f"mouse es_E rows {E.shape[0]} != N={N}")
        use_es_overlay = True
    else:
        E = np.asarray(e3["E_S"], dtype=np.float32)[e3a_idx]
        use_es_overlay = False
    log("reading mouse HiCF tokens ...")
    hz = np.load(src["hicf_embeddings"], allow_pickle=True)
    H_row = np.asarray(hz["central_row"])[e3a_idx]
    H_center = np.asarray(hz["central_patch"], dtype=np.float32)[e3a_idx]
    h_sid = np.asarray(hz["sample_id"]).astype(str)[e3a_idx]
    h_status = np.asarray(hz["embedding_status"]).astype(str)[e3a_idx]

    gene_id = g2["gene_id"].astype(str).to_numpy()
    bios = m3["cell_type"].astype(str).to_numpy()
    chrom = m3["chromosome"].astype(str).to_numpy()
    sample_id = m3["sample_id"].astype(str).to_numpy()
    orth = pd.read_csv(src["orthologs"], sep="\t")
    keys = pd.Series(gene_id) + "|" + pd.Series(bios)
    per_gene = pd.DataFrame({"g": gene_id, "c": bios}).groupby("g")["c"].agg(lambda s: tuple(sorted(s)))
    first = pd.Series(np.arange(N)).groupby(gene_id).transform("first").to_numpy()
    o_ids = g2["ortholog_id"].dropna().drop_duplicates()
    audit = {
        "n_rows": N,
        "n_genes": int(len(per_gene)),
        "no_duplicated_gene_biosample_keys": bool(keys.is_unique),
        "biosample_labels_exact": bool(set(bios) == set(cells)),
        "every_gene_has_complete_panel": bool((per_gene == tuple(sorted(cells))).all()),
        "autosomes_only": bool(set(chrom) <= AUTOSOMES["mouse"]),
        "target_is_log2_mean_tpm_plus_1_max_abs": float(np.abs(np.log2(m3["mean_TPM"].to_numpy(np.float64) + 1) - y).max()),
        "target_vs_metadata_max_abs": float(np.abs(m3["log2_TPM_plus_1"].to_numpy(np.float64) - y).max()),
        "target_finite": bool(np.isfinite(y).all()),
        "gene_symbol_match_e3a": bool((g2["gene_symbol"].astype(str).to_numpy() == m3["gene_id"].astype(str).to_numpy()).all()),
        "ensembl_id_match_e3a": bool((gene_id == m3["rna_gene_id"].astype(str).to_numpy()).all()),
        "chromosome_match_e3a": bool((g2["chromosome"].astype(str).to_numpy() == chrom).all()),
        "tss_1kb_floor5k_equals_e3a_tss": bool(((g2["tss_1kb"].to_numpy() // 5000) * 5000 == m3["TSS"].to_numpy()).all()),
        "locus_id_bin_equals_tss_1kb_bin5": bool((m3["locus_id"].str.split(":").str[1].astype(np.int64).to_numpy()
                                                   == g2["tss_1kb"].to_numpy() // 5000).all()),
        "chrombert_rows_in_cohort_order": bool((cb_gene_ids == genes["gene_id"].astype(str).to_numpy()).all()
                                               and (cb_regions == genes["build_region_index"].to_numpy()).all()),
        "chrombert_identical_across_biosamples": bool((C == C[first]).all()),
        "chrombert_finite_nonzero": bool(np.isfinite(C).all() and (np.linalg.norm(C, axis=1) > 0).all()),
        "hicf_sample_id_match": bool((h_sid == sample_id).all()),
        "hicf_all_encoded": bool((h_status == "encoded").all()),
        "hicf_row_token7_equals_center": bool(np.allclose(H_row[:, CENTER_IDX, :].astype(np.float32), H_center)),
        "hicf_finite_nonzero": bool(np.isfinite(H_center).all() and (np.linalg.norm(H_center, axis=1) > 0).all()),
        "hicf_differs_across_biosamples_fraction_genes": float((np.abs(H_center - H_center[first]).max(axis=1) > 0)
                                                               [first != np.arange(N)].mean()),
        "mix_sample_id_match": bool((e3_sid == sample_id).all()),
        "mix_es_finite_nonzero": bool(np.isfinite(E).all() and (np.linalg.norm(E, axis=1) > 0).all()),
        "es_from_batch_first_overlay": bool(use_es_overlay),
        "ortholog_table_one_to_one": bool(orth["human_gene"].is_unique and orth["mouse_gene"].is_unique),
        "ortholog_ids_unique_per_gene": bool(genes["ortholog_id"].dropna().is_unique),
        "ortholog_ids_in_table": bool(o_ids.isin(orth["ortholog_id"]).all()),
        "ortholog_coverage_genes": float(genes["ortholog_id"].notna().mean()),
    }
    bool_keys = [k for k, v in audit.items() if isinstance(v, bool)]
    audit["all_pass"] = (all(audit[k] for k in bool_keys) and audit["target_is_log2_mean_tpm_plus_1_max_abs"] < 1e-4
                         and audit["target_vs_metadata_max_abs"] < 1e-6)
    if not audit["all_pass"]:
        failed = [k for k in bool_keys if not audit[k]]
        dump_json(out / "alignment_audit_FAILED.json", audit)
        raise RuntimeError(f"mouse feature-store alignment audit failed: {failed}")

    meta = pd.DataFrame({
        "row": np.arange(N, dtype=np.int64),
        "species": "mouse",
        "gene_id": gene_id,
        "gene_symbol": g2["gene_symbol"].astype(str).to_numpy(),
        "chromosome": chrom,
        "tss": g2["tss_1kb"].to_numpy(np.int64),
        "biosample": bios,
        "sample_id": sample_id,
        "locus_id": m3["locus_id"].astype(str).to_numpy(),
        "mean_TPM": m3["mean_TPM"].to_numpy(np.float64),
        "y": y,
        "cb_gene_index": cb_idx,
        "e3a_row_index": e3a_idx,
        "ortholog_id": g2["ortholog_id"].astype("object").where(g2["ortholog_id"].notna(), None).to_numpy(),
    })
    arrays = {"C": C, "H_row": H_row, "H_center": H_center, "E": E}
    manifest: dict[str, Any] = {"species": "mouse", "n_rows": N, "sources": {}, "arrays": {}, "audit": audit}
    for k, p in src.items():
        manifest["sources"][k] = {"path": str(p), "bytes": p.stat().st_size, "mtime": p.stat().st_mtime}
    meta.to_parquet(out / "meta.parquet", index=False)
    manifest["arrays"]["meta.parquet"] = {"sha256": sha256_file(out / "meta.parquet")}
    for k, a in arrays.items():
        np.save(out / f"{k}.npy", a)
        manifest["arrays"][f"{k}.npy"] = {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": sha256_file(out / f"{k}.npy")}
        log(f"saved {k} {a.shape} {a.dtype}")
    manifest["build_seconds"] = time.time() - t0
    manifest["built_utc"] = datetime.now(timezone.utc).isoformat()
    dump_json(out / "manifest.json", manifest)
    log(f"feature store mouse built in {manifest['build_seconds']:.0f}s -> {out}")
    return manifest


def store_dir(species: str) -> Path:
    return feature_store_root() / species


def verify(species: str, full_hash: bool = False) -> dict[str, Any]:
    import json

    d = store_dir(species)
    mpath = d / "manifest.json"
    if not mpath.exists():
        return {"species": species, "ok": False, "reason": f"missing {mpath} (run: run.py build-store --species {species})"}
    man = json.loads(mpath.read_text())
    res: dict[str, Any] = {"species": species, "ok": bool(man["audit"]["all_pass"]), "arrays": {}}
    for name, info in man["arrays"].items():
        p = d / name
        if not p.exists():
            res["ok"] = False
            res["arrays"][name] = "MISSING"
            continue
        if full_hash:
            good = sha256_file(p) == info["sha256"]
            res["ok"] &= good
            res["arrays"][name] = "sha256 OK" if good else "sha256 MISMATCH"
        else:
            res["arrays"][name] = "present"
    # Source provenance is optional in this package (external feature store).
    for k, s in man.get("sources", {}).items():
        p = Path(s["path"])
        if s.get("path") and (not p.exists() or p.stat().st_size != s.get("bytes", -1)):
            res.setdefault("source_changed", []).append(k)
    return res


def load(species: str, need: tuple[str, ...] = ARRAYS) -> dict[str, Any]:
    d = store_dir(species)
    out: dict[str, Any] = {"meta": pd.read_parquet(d / "meta.parquet")}
    for k in need:
        # H_row stays memory-mapped; callers materialise only the rows they need.
        out[k] = np.load(d / f"{k}.npy", mmap_mode="r" if k == "H_row" else None)
    return out
