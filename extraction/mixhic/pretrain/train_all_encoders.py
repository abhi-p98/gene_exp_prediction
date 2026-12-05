#!/usr/bin/env python3
"""Build shards and train all fold-mapped E-S encoders (or a subset).

Writes ``{es_checkpoints}/{encoder_id}/best.pt`` for each config.
Does not use official MIX-HIC pretrained weights.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from extraction.bootstrap import ensure_sys_path
from extraction.mixhic.pretrain.build_shards import build_config_shards
from extraction.mixhic.pretrain.pairing import E_PRETRAIN_CONFIGS
from extraction.mixhic.pretrain import train_es as train_es_mod
from extraction.mixhic.protocol import es_checkpoint_root, shards_root

ensure_sys_path()


def train_one(
    config_id: str,
    *,
    force: bool = False,
    smoke: bool = False,
    smoke_epochs: int = 2,
    allow_cpu: bool = False,
    device: str = "",
) -> dict:
    out_dir = es_checkpoint_root() / config_id
    best = out_dir / "best.pt"
    if best.is_file() and not force and not smoke:
        return {"config_id": config_id, "status": "already_done", "best": str(best)}

    shard_dir = shards_root() / config_id
    need_shards = not (shard_dir / "train.npz").is_file() or not (shard_dir / "val.npz").is_file() or force
    if need_shards:
        print(f"=== Building shards for {config_id} ===", flush=True)
        build_config_shards(config_id, shard_dir, allow_hicstraw=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        # tiny subset for CI / wiring checks
        from extraction.mixhic.pretrain.pairing import write_smoke_dataset

        smoke_dir = out_dir / "smoke_data"
        write_smoke_dataset(smoke_dir, config_id=config_id, n_train=32, n_val=8)
        argv = [
            "--smoke",
            "--train-npz",
            str(smoke_dir / "smoke_train.npz"),
            "--out-dir",
            str(out_dir),
            "--config-id",
            config_id,
            "--epochs",
            str(smoke_epochs),
        ]
        if device:
            argv += ["--device", device]
        try:
            train_es_mod.main(argv)
        except SystemExit as e:
            if int(getattr(e, "code", 1) or 0) != 0:
                raise
        # promote smoke ckpt to best.pt only for smoke path (not for production)
        smoke_ckpt = out_dir / "smoke_checkpoint.pt"
        if smoke_ckpt.is_file():
            shutil.copy2(smoke_ckpt, out_dir / "best.pt")
        return {"config_id": config_id, "status": "smoke_done", "best": str(out_dir / "best.pt")}

    argv = [
        "--full",
        "--config-id",
        config_id,
        "--out-dir",
        str(out_dir),
        "--train-npz",
        str(shard_dir / "train.npz"),
        "--val-npz",
        str(shard_dir / "val.npz"),
    ]
    if allow_cpu:
        argv.append("--allow-cpu")
    if device:
        argv += ["--device", device]
    try:
        train_es_mod.main(argv)
    except SystemExit as e:
        if int(getattr(e, "code", 1) or 0) != 0:
            raise
    return {"config_id": config_id, "status": "trained", "best": str(out_dir / "best.pt")}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-id", default=None, help="Single encoder id (default: all 7)")
    ap.add_argument("--all", action="store_true", help="Train all encoder configs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Short wiring smoke (not paper-quality)")
    ap.add_argument("--smoke-epochs", type=int, default=2)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    if args.config_id:
        ids = [args.config_id]
    elif args.all or not args.config_id:
        ids = list(E_PRETRAIN_CONFIGS.keys())
    else:
        ids = [args.config_id]

    summary = {}
    for cid in ids:
        if cid not in E_PRETRAIN_CONFIGS:
            raise SystemExit(f"Unknown config-id {cid}; choose from {list(E_PRETRAIN_CONFIGS)}")
        summary[cid] = train_one(
            cid,
            force=args.force,
            smoke=args.smoke,
            smoke_epochs=args.smoke_epochs,
            allow_cpu=args.allow_cpu,
            device=args.device,
        )
        print(json.dumps(summary[cid], indent=2), flush=True)
    print(json.dumps({"status": "ok", "encoders": summary}, indent=2))


if __name__ == "__main__":
    main()
