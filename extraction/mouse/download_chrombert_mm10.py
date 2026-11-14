#!/usr/bin/env python3
"""Download ChromBERT mm10 (5k regulators, 1 kb) resources from the same HF revision used for hg38.

Layout mirrors cache/chrombert/hg38_1kb: checkpoint/, config/, <name>.hdf5(.gz).
Writes final_eval/mouse_prep/chrombert_mm10/resource_manifest.json with bytes + sha256.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from extraction.bootstrap import ensure_sys_path
from extraction.config import mouse_paths, work_dir
ensure_sys_path()
_M = mouse_paths()
REPO = work_dir()
ROOT = Path(_M["out_dir"]) / "chrombert_mm10"
HF_REPO = "TongjiZhanglab/chrombert"
REVISION = "721c67aecb0789c4eb204bc304f21779de7cd201"  # same revision as cache/chrombert/hg38_1kb

REQUIRED = {
    "mm10_5k_1kb_pretrain.ckpt": "checkpoint",
    "mm10_5k_1kb.hdf5.gz": ".",
    "mm10_5k_1kb_region.bed": "config",
    "mm10_5k_mask_matrix.tsv": "config",
    "mm10_5k_meta.json": "config",
    "mm10_5k_meta.tsv": "config",
    "mm10_5k_regulators_list.txt": "config",
}
# Reference-only (not model inputs): precomputed region embeddings and gene meta, for cross-checking extraction.
OPTIONAL = {
    "mm10_5k_factors_list.txt": "config",
    "mm10_1kb_region_emb.npy": "reference",
    "mm10_1kb_gene_meta.tsv": "reference",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    listing = set(HfApi().list_repo_files(HF_REPO, repo_type="dataset", revision=REVISION))
    missing_required = [f for f in REQUIRED if f not in listing]
    if missing_required:
        raise SystemExit(f"required files absent at revision {REVISION}: {missing_required}")
    files = []
    for name, sub in {**REQUIRED, **{k: v for k, v in OPTIONAL.items() if k in listing}}.items():
        dest_dir = ROOT / sub
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / name
        if not dest.is_file():
            print(f"downloading {name} ...", flush=True)
            got = Path(hf_hub_download(HF_REPO, name, repo_type="dataset", revision=REVISION, local_dir=dest_dir))
            if got.resolve() != dest.resolve():
                shutil.move(str(got), dest)
        files.append({"relative_path": str(dest.relative_to(ROOT)), "source": f"huggingface://{HF_REPO}@{REVISION}/{name}",
                      "bytes": dest.stat().st_size, "sha256": sha256(dest), "required": name in REQUIRED})
        print(f"  ok {name} {files[-1]['bytes']} {files[-1]['sha256'][:12]}", flush=True)

    gz = ROOT / "mm10_5k_1kb.hdf5.gz"
    h5 = ROOT / "mm10_5k_1kb.hdf5"
    if not h5.is_file():
        print("decompressing hdf5 ...", flush=True)
        tmp = h5.with_suffix(".hdf5.partial")
        with gzip.open(gz, "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 24)
        tmp.rename(h5)
    files.append({"relative_path": h5.name, "source": f"derived:gunzip {gz.name}", "bytes": h5.stat().st_size,
                  "sha256": sha256(h5), "required": True})

    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "repo": f"{HF_REPO} (HF dataset)",
                "revision": REVISION, "genome": "mm10", "resolution": "1kb", "project_data_root": str(ROOT),
                "optional_absent_at_revision": [k for k in OPTIONAL if k not in listing], "files": files}
    (ROOT / "resource_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
