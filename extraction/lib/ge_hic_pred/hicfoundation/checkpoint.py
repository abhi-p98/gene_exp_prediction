"""HiCFoundation checkpoint metadata and loading verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from ge_hic_pred.constants import REPO_ROOT

CHECKPOINT_URL = (
    "https://huggingface.co/wang3702/hicfoundation_models/resolve/main/hicfoundation_pretrain.pth.tar"
)
CHECKPOINT_FILENAME = "hicfoundation_pretrain.pth.tar"


def _default_checkpoint() -> Path:
    try:
        from extraction.config import hic_paths

        return Path(hic_paths()["checkpoint"])
    except Exception:
        return (
            REPO_ROOT / "foundation_tools" / "HiCFoundation" / "checkpoints" / CHECKPOINT_FILENAME
        )


DEFAULT_CHECKPOINT = _default_checkpoint()
MANIFEST_PATH = REPO_ROOT / "diagnostics" / "hicfoundation" / "checkpoint_manifest.json"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(path: Path | None = None, write_manifest: bool = True) -> dict[str, Any]:
    """Verify checkpoint exists, record hash/size, and test torch.load structure."""
    ckpt_path = path or DEFAULT_CHECKPOINT
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    stat = ckpt_path.stat()
    digest = sha256_file(ckpt_path)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    required_keys = {"model"}
    optional_keys = {"optimizer", "scaler", "epoch"}
    missing = sorted(required_keys - set(checkpoint.keys()))
    model_keys = len(checkpoint.get("model", {}))

    report: dict[str, Any] = {
        "source_url": CHECKPOINT_URL,
        "local_path": str(ckpt_path),
        "file_size_bytes": stat.st_size,
        "file_size_gb": round(stat.st_size / (1024**3), 4),
        "sha256": digest,
        "epoch": checkpoint.get("epoch"),
        "top_level_keys": sorted(checkpoint.keys()),
        "optional_keys_present": sorted(set(checkpoint.keys()) & optional_keys),
        "missing_required_keys": missing,
        "n_model_state_keys": model_keys,
        "structure_ok": not missing and model_keys > 0,
    }

    if write_manifest:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(report, indent=2) + "\n")

    return report
