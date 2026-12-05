#!/usr/bin/env python3
"""Train one fold-safe E-S encoder (batch_first multimodal Uformer).

Trains from random initialization. Official MIX-HIC NeurIPS weights are **not**
loaded — they are incompatible with this epi Transformer layout.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from extraction.bootstrap import ensure_sys_path
from extraction.mixhic.es_uformer import ESUformerGraphFuse
from extraction.mixhic.pretrain.dataset import ManifestPairDataset, PairedEpiMapNPZ
from extraction.mixhic.protocol import es_checkpoint_root, shards_root

ensure_sys_path()

DEFAULTS = {
    "num_heads": 4,
    "embed_dim": 256,
    "dropout": 0.0,
    "depths": 2,
    "lr": 1e-5,
    "weight_decay": 1e-6,
    "batch_size": 32,
    "contras_ratio": 0.5,
    "loss_mode": "translation",
    "max_epochs": 80,
    "patience": 10,
    "min_epochs_full_loss": 15,
    "num_workers": 4,
}

META_LABEL = {
    "encoder_label": "project-trained MIX-HIC-style E-S (batch_first)",
    "official_mixhic_weights_used": False,
    "architecture": "ESUformerGraphFuse",
    "batch_first": True,
}


def unpack_losses(out):
    if isinstance(out, (tuple, list)) and len(out) == 3:
        return out[0], out[1], out[2]
    raise RuntimeError(f"Unexpected loss structure: {type(out)}")


def total_loss(contra, trans, orth, epoch: int, contras_ratio: float):
    if epoch < 10:
        return contra, "contra_only"
    return contras_ratio * (contra + orth) + (1.0 - contras_ratio) * trans, "full"


def selection_loss(contra, trans, orth, contras_ratio: float):
    return contras_ratio * (contra + orth) + (1.0 - contras_ratio) * trans


def run_epoch(model, loader, opt, device, epoch: int, contras_ratio: float, train: bool, max_steps: int | None = None):
    if train:
        model.train()
    else:
        model.eval()
    sums = {"contra": 0.0, "trans": 0.0, "orth": 0.0, "total": 0.0, "select": 0.0}
    n = 0
    mode = "contra_only" if epoch < 10 else "full"
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for amap, epi in loader:
            amap = amap.to(device, non_blocking=True)
            epi = epi.to(device, non_blocking=True)
            contra, trans, orth = unpack_losses(model(amap, epi))
            loss, mode = total_loss(contra, trans, orth, epoch, contras_ratio)
            sel = selection_loss(contra, trans, orth, contras_ratio)
            if not torch.isfinite(loss) or not torch.isfinite(sel):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} train={train}")
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sums["contra"] += float(contra.detach())
            sums["trans"] += float(trans.detach())
            sums["orth"] += float(orth.detach())
            sums["total"] += float(loss.detach())
            sums["select"] += float(sel.detach())
            n += 1
            if max_steps is not None and n >= max_steps:
                break
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["n_batches"] = n
    out["loss_mode"] = mode if n else ("contra_only" if epoch < 10 else "full")
    return out


def save_checkpoint(path: Path, model, opt, epoch: int, meta: dict, best_val: float | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "best_val_total": best_val,
            "meta": meta,
        },
        path,
    )


def _make_dataset(npz_path: str, index_csv: str):
    if index_csv:
        return ManifestPairDataset(Path(index_csv))
    if not npz_path:
        raise ValueError("Provide --train-npz/--val-npz or --train-index/--val-index")
    return PairedEpiMapNPZ(Path(npz_path))


def run_smoke(args) -> dict:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = PairedEpiMapNPZ(Path(args.train_npz))
    loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True)
    model = ESUformerGraphFuse(
        num_heads=args.num_heads,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        depths=args.depths,
        mode="pretrain",
        loss_mode=args.loss_mode,
    ).to(device)
    audit = model.architecture_audit()
    if not audit["all_batch_first_true"]:
        raise RuntimeError(f"batch_first missing: {audit}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    p0 = next(model.parameters()).detach().clone()
    hist = []
    epoch_offset = int(getattr(args, "epoch_offset", 0) or 0)
    max_steps = getattr(args, "max_steps", None)
    for ep in range(args.epochs):
        stats = run_epoch(
            model, loader, opt, device, ep + epoch_offset, args.contras_ratio, train=True, max_steps=max_steps
        )
        hist.append({"epoch": ep, "logical_epoch": ep + epoch_offset, **stats})
    p1 = next(model.parameters()).detach()
    delta = float((p1 - p0).abs().max())
    ckpt = Path(args.out_dir) / "smoke_checkpoint.pt"
    save_checkpoint(ckpt, model, opt, args.epochs, {**META_LABEL, "smoke": True, "defaults": DEFAULTS})
    return {
        "device": str(device),
        "n_train": len(train_ds),
        "history": hist,
        "param_update_max_abs": delta,
        "param_updated": delta > 0,
        "checkpoint": str(ckpt),
        "architecture_audit": audit,
        "finite_losses": all(np.isfinite(h["total"]) for h in hist),
        "pass": bool(delta > 0 and all(np.isfinite(h["total"]) for h in hist) and audit["all_batch_first_true"]),
    }


def run_full(args) -> dict:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA required for full E-S pretrain (pass --allow-cpu to override)")

    train_ds = _make_dataset(args.train_npz, args.train_index)
    val_ds = _make_dataset(args.val_npz, args.val_index)
    nw = 0 if args.train_index or args.val_index else args.num_workers
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=device.type == "cuda", drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=device.type == "cuda"
    )

    model = ESUformerGraphFuse(
        num_heads=args.num_heads,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        depths=args.depths,
        mode="pretrain",
        loss_mode=args.loss_mode,
    ).to(device)
    audit = model.architecture_audit()
    if not audit["all_batch_first_true"]:
        raise RuntimeError(audit)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        **META_LABEL,
        "config_id": args.config_id,
        "train_npz": str(args.train_npz) if args.train_npz else None,
        "val_npz": str(args.val_npz) if args.val_npz else None,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "hparams": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "contras_ratio": args.contras_ratio,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "num_heads": args.num_heads,
            "embed_dim": args.embed_dim,
            "depths": args.depths,
            "dropout": args.dropout,
            "loss_mode": args.loss_mode,
        },
        "selection": (
            "lowest full multimodal validation select-loss on chr4 shards "
            "(eligible only for epoch>=10); NOT gene-expression metrics"
        ),
        "init": "random (not official MIX-HIC pretrained weights)",
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2) + "\n")

    history = []
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    t0 = time.time()
    max_steps = getattr(args, "max_steps", None)
    for epoch in range(args.epochs):
        tr = run_epoch(
            model, train_loader, opt, device, epoch, args.contras_ratio, train=True, max_steps=max_steps
        )
        va = run_epoch(
            model, val_loader, opt, device, epoch, args.contras_ratio, train=False, max_steps=max_steps
        )
        row = {"epoch": epoch, "train": tr, "val": va, "seconds_elapsed": time.time() - t0}
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_total": tr["total"],
                    "val_total": va["total"],
                    "val_select": va["select"],
                    "mode": tr["loss_mode"],
                }
            ),
            flush=True,
        )

        save_checkpoint(out_dir / "last.pt", model, opt, epoch, meta, best_val)
        val_select = float(va["select"])
        if epoch >= 10:
            if val_select < best_val - 1e-6:
                best_val = val_select
                best_epoch = epoch
                stale = 0
                save_checkpoint(out_dir / "best.pt", model, opt, epoch, meta, best_val)
                (out_dir / "best_meta.json").write_text(
                    json.dumps(
                        {
                            "best_epoch": best_epoch,
                            "best_val_select": best_val,
                            "best_val_total": float(va["total"]),
                            "selection_metric": "full multimodal val",
                            **meta,
                        },
                        indent=2,
                    )
                    + "\n"
                )
            else:
                stale += 1

        if epoch >= 10 + max(args.min_epochs_full_loss - 1, 0) and stale >= args.patience:
            print(json.dumps({"early_stop": True, "epoch": epoch, "best_epoch": best_epoch}), flush=True)
            break

    summary = {
        "best_epoch": int(best_epoch),
        "best_val_total": float(best_val),
        "n_epochs_ran": int(len(history)),
        "seconds": float(time.time() - t0),
        "architecture_audit": audit,
        "history_path": str(out_dir / "history.json"),
        "best_checkpoint": str(out_dir / "best.pt"),
        "meta": meta,
        "pass": bool(best_epoch >= 0 and np.isfinite(best_val)),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-npz", type=str, default="")
    p.add_argument("--val-npz", type=str, default="")
    p.add_argument("--train-index", type=str, default="")
    p.add_argument("--val-index", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--config-id", type=str, default="human_all3_trainChrom")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--contras-ratio", type=float, default=DEFAULTS["contras_ratio"])
    p.add_argument("--num-heads", type=int, default=DEFAULTS["num_heads"])
    p.add_argument("--embed-dim", type=int, default=DEFAULTS["embed_dim"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--depths", type=int, default=DEFAULTS["depths"])
    p.add_argument("--loss-mode", type=str, default=DEFAULTS["loss_mode"])
    p.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    p.add_argument("--min-epochs-full-loss", type=int, default=DEFAULTS["min_epochs_full_loss"])
    p.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    p.add_argument("--device", type=str, default="")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--epoch-offset", type=int, default=0)
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap optimizer steps per epoch (smoke/integration; default: full epoch)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.out_dir:
        args.out_dir = str(es_checkpoint_root() / args.config_id)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.full:
        if not args.val_npz and not args.val_index:
            # default to shards
            sd = shards_root() / args.config_id
            args.train_npz = args.train_npz or str(sd / "train.npz")
            args.val_npz = args.val_npz or str(sd / "val.npz")
        if not Path(args.train_npz).is_file() and not args.train_index:
            raise SystemExit(f"Missing train shards: {args.train_npz} (run build_shards first)")
        if not Path(args.val_npz).is_file() and not args.val_index:
            raise SystemExit(f"Missing val shards: {args.val_npz}")
        if args.epochs <= 5:
            args.epochs = DEFAULTS["max_epochs"]
        report = run_full(args)
        # also publish best.pt path as the public encoder checkpoint name
        best = Path(args.out_dir) / "best.pt"
        print(json.dumps({"pass": report["pass"], "best_epoch": report["best_epoch"], "best": str(best)}, indent=2))
        raise SystemExit(0 if report["pass"] else 1)

    if not args.train_npz:
        raise SystemExit("--train-npz required for smoke (or use --full)")
    report = run_smoke(args)
    path = Path(args.out_dir) / "smoke_train_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pass": report["pass"], "path": str(path)}, indent=2))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
