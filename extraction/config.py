"""Load extraction paths from configs/paths.yaml (or GE_GATES_PATHS)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ge_gates.paths import PROJECT_ROOT, get_paths, resolve_path

EXTRACTION_ROOT = Path(__file__).resolve().parent


def extraction_cfg() -> dict[str, Any]:
    cfg = dict(get_paths().get("extraction") or {})
    return cfg


def work_dir() -> Path:
    cfg = extraction_cfg()
    p = resolve_path(cfg.get("work_dir", "extraction_work"))
    assert p is not None
    p.mkdir(parents=True, exist_ok=True)
    return p


def foundation_tools_root() -> Path:
    cfg = extraction_cfg()
    p = resolve_path(cfg.get("foundation_tools"))
    if p is None:
        raise FileNotFoundError(
            "extraction.foundation_tools is not set in paths.yaml "
            "(directory containing ChromBERT/, HiCFoundation/, MIX-HIC/)."
        )
    return p


def optional_path(key: str, *parts: str) -> Path | None:
    """Resolve extraction.<key> or nested dict path."""
    cfg = extraction_cfg()
    cur: Any = cfg
    for part in (key, *parts) if parts else (key,):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if cur is None or cur == "":
        return None
    return resolve_path(cur)


def require_path(label: str, path: Path | None) -> Path:
    if path is None:
        raise FileNotFoundError(f"Missing required extraction path: {label}")
    return path


def chrombert_paths() -> dict[str, Path]:
    cfg = extraction_cfg().get("chrombert") or {}
    ft = foundation_tools_root()
    wd = work_dir()
    # Prefer a single tree under foundation_tools/ for cloners; fall back to work_dir cache.
    default_data = ft / "ChromBERT" / "data" / "hg38_1kb"
    if not default_data.is_dir():
        default_data = wd / "cache" / "chrombert" / "hg38_1kb"
    data = resolve_path(cfg.get("data_dir")) or default_data
    return {
        "src": resolve_path(cfg.get("src")) or (ft / "ChromBERT"),
        "data_dir": data,
        "checkpoint": resolve_path(cfg.get("checkpoint")) or (data / "checkpoint" / "hg38_6k_1kb_pretrain.ckpt"),
        "hdf5": resolve_path(cfg.get("hdf5")) or (data / "hg38_6k_1kb.hdf5"),
        "mask_tsv": resolve_path(cfg.get("mask_tsv")) or (data / "config" / "hg38_6k_mask_matrix.tsv"),
        "cohort_dir": resolve_path(cfg.get("cohort_dir")) or (wd / "chrombert" / "cohort"),
        "cache_dir": resolve_path(cfg.get("cache_dir")) or (wd / "chrombert" / "cache"),
        "mapping": resolve_path(cfg.get("mapping")),  # optional gene↔region map parquet
    }


def hic_paths() -> dict[str, Any]:
    cfg = extraction_cfg().get("hicfoundation") or {}
    ft = foundation_tools_root()
    wd = work_dir()
    files = cfg.get("hic_files") or {}
    return {
        "checkpoint": resolve_path(cfg.get("checkpoint"))
        or (ft / "HiCFoundation" / "checkpoints" / "hicfoundation_pretrain.pth.tar"),
        "out_dir": resolve_path(cfg.get("out_dir")) or (wd / "hicfoundation"),
        "hic_files": {k: resolve_path(v) for k, v in files.items()},
        "gtf": resolve_path(cfg.get("gtf")),
    }


def mixhic_paths() -> dict[str, Any]:
    cfg = extraction_cfg().get("mixhic") or {}
    ft = foundation_tools_root()
    wd = work_dir()
    loop = resolve_path(cfg.get("loop_detection")) or (ft / "MIX-HIC" / "loop_detection")
    return {
        "loop_detection": loop,
        "checkpoint": resolve_path(cfg.get("checkpoint"))
        or (loop / "checkpoints" / "pretrain" / "pretrain_dim256.pt"),
        "e0_cache": resolve_path(cfg.get("e0_cache")) or (wd / "mixhic" / "e0_cache"),
        "e2_out": resolve_path(cfg.get("e2_out")) or (wd / "mixhic" / "E2_embeddings"),
        "e3a_out": resolve_path(cfg.get("e3a_out")) or (wd / "mixhic" / "E3A_dataset"),
        "tracks": cfg.get("tracks") or {},
        "tpm_tables": cfg.get("tpm_tables") or {},
    }


def mouse_paths() -> dict[str, Any]:
    cfg = extraction_cfg().get("mouse") or {}
    wd = work_dir()
    files = cfg.get("hic_files") or {}
    return {
        "out_dir": resolve_path(cfg.get("out_dir")) or (wd / "mouse"),
        "hic_files": {k: resolve_path(v) for k, v in files.items()},
        "chrombert_data": resolve_path(cfg.get("chrombert_data")),
        "chrombert_checkpoint": resolve_path(cfg.get("chrombert_checkpoint")),
    }


def feature_sources_for_assemble() -> dict[str, dict[str, str]]:
    """Map work_dir intermediates into ge_gates feature_sources-style paths when unset."""
    wd = work_dir()
    cb = chrombert_paths()
    hic = hic_paths()
    mix = mixhic_paths()
    mouse = mouse_paths()
    return {
        "human": {
            "cohort_rows": str(cb["cohort_dir"] / "e3a_cb_common_rows.parquet"),
            "cohort_genes": str(cb["cohort_dir"] / "e3a_cb_common_genes.parquet"),
            "cohort_features": str(cb["cohort_dir"] / "e3a_cb_common_features.npz"),
            "chrombert_region_emb": str(cb["cache_dir"] / "chrombert_region_emb.hdf5"),
            "hicf_tss_row": str(hic["out_dir"] / "phase1_tss_row" / "phase1_nxt.npz"),
            "mix_e3a_embeddings": str(Path(mix["e3a_out"]) / "human" / "embeddings_primary.npz"),
            "mix_e3a_metadata": str(Path(mix["e3a_out"]) / "human" / "metadata_primary.parquet"),
            "gene_symbols": str(wd / "manifests" / "human_genes_tss_hg38.csv"),
            "split_plan": str(wd / "splits" / "final_split_plan.json"),
        },
        "mouse": {
            "cohort_genes": str(Path(mouse["out_dir"]) / "cohort_lock" / "mouse_cohort_genes.parquet"),
            "cohort_lock": str(Path(mouse["out_dir"]) / "cohort_lock" / "lock.json"),
            "split_plan": str(Path(mouse["out_dir"]) / "cohort_lock" / "mouse_split_plan.json"),
            "chrombert_region_emb": str(Path(mouse["out_dir"]) / "chrombert_mouse" / "chrombert_region_emb.hdf5"),
            "hicf_embeddings": str(Path(mouse["out_dir"]) / "hicf" / "mouse" / "embeddings_primary.npz"),
            "mix_e3a_embeddings": str(Path(mix["e3a_out"]) / "mouse" / "embeddings_primary.npz"),
            "mix_e3a_metadata": str(Path(mix["e3a_out"]) / "mouse" / "metadata_primary.parquet"),
        },
    }
