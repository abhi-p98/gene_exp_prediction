#!/usr/bin/env python3
"""Verify imports, hyperparameters, and (optionally) feature-store access — no training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-data", action="store_true", help="Load feature-store metadata")
    p.add_argument("--check-fold", default=None, help="experiment/fold to build (e.g. E01_human_chrom/all)")
    p.add_argument("--device-smoke", action="store_true", help="Instantiate models and run one forward pass on CPU")
    p.add_argument("--check-extraction", action="store_true", help="Validate extraction config / foundation_tools")
    args = p.parse_args()

    report = {"ok": True, "checks": []}

    def ok(name, detail=None):
        report["checks"].append({"name": name, "ok": True, "detail": detail})
        print(f"PASS  {name}" + (f" — {detail}" if detail else ""))

    def fail(name, detail):
        report["ok"] = False
        report["checks"].append({"name": name, "ok": False, "detail": detail})
        print(f"FAIL  {name} — {detail}")

    # Imports
    try:
        from ge_gates import MODELS
        from ge_gates.hyperparams import config_id, list_studies, winner_for
        from ge_gates.models.registry import SPECS, make_model
        from ge_gates.protocol import PHASE2_FOLDS, SEEDS
        from ge_gates.trainer.cfg_patch import patched_train_cfg

        ok("imports", f"models={list(MODELS)}")
    except Exception as e:
        fail("imports", repr(e))
        print(json.dumps(report, indent=2))
        sys.exit(1)

    # Hyperparameter catalog integrity
    try:
        rows = list_studies()
        assert len(rows) == 27
        for r in rows:
            hp = {"lr": r["learning_rate"], "weight_decay": r["weight_decay"], "dropout": r["dropout"]}
            assert config_id(hp) == r["config_id"], (config_id(hp), r["config_id"], r)
            w = winner_for(r["architecture"], r["experiment"], r["fold"])
            assert w["config_id"] == r["config_id"]
        assert len(SEEDS) == 20
        assert len(PHASE2_FOLDS) == 9
        ok("hyperparameters", "27 winners; config_id recomputation matches")
    except Exception as e:
        fail("hyperparameters", repr(e))

    # Model construction + forward
    if args.device_smoke:
        try:
            import numpy as np
            import torch

            for name in SPECS:
                with patched_train_cfg({"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1}):
                    m = make_model(name, seed=42)
                m.eval()
                if name.startswith("GES_"):
                    t = torch.randn(4, 768)
                    s = torch.randn(4, 1024)
                    y = m(t, s)
                else:
                    x = torch.randn(4, 2816)
                    y = m(x)
                assert y.shape == (4,), y.shape
                nparam = sum(p.numel() for p in m.parameters() if p.requires_grad)
                expected = SPECS[name][3]
                # Allow tiny drift from init-only buffers; params should match exactly.
                assert nparam == expected, (name, nparam, expected)
            ok("model_forward", "3 architectures construct and forward on CPU")
        except Exception as e:
            fail("model_forward", repr(e))

    if args.check_data or args.check_fold:
        try:
            from ge_gates.data.store import load, store_dir, verify
            from ge_gates.paths import feature_store_root

            root = feature_store_root()
            ok("feature_store_path", str(root))
            for sp in ("human", "mouse"):
                v = verify(sp, full_hash=False)
                detail = f"{store_dir(sp)} arrays={list(v.get('arrays', {}))}"
                if not (store_dir(sp) / "meta.parquet").exists():
                    fail(f"store_{sp}", f"missing meta.parquet under {store_dir(sp)}")
                else:
                    meta = load(sp, need=())["meta"]
                    ok(f"store_{sp}", f"rows={len(meta)}; {detail}")
        except Exception as e:
            fail("feature_store", repr(e))

    if args.check_fold:
        try:
            exp, fold = args.check_fold.split("/", 1)
            from ge_gates.data.folds import build_fold
            from ge_gates.data.scaling import scaled_arrays

            fd = build_fold(exp, fold, "final", unseal_final=True, need=("C", "H_center", "E"))
            arrays = scaled_arrays(fd)
            ok(
                "fold_load",
                f"train={len(fd.tr)} val={len(fd.va)} final={len(fd.eval_rows.get('final', []))} "
                f"C={arrays['C'].shape} H={arrays['H'].shape} E={arrays['E'].shape}",
            )
        except Exception as e:
            fail("fold_load", repr(e))

    if args.check_extraction:
        try:
            from extraction import STAGES
            from extraction.config import foundation_tools_root, hic_paths, work_dir

            ft = foundation_tools_root()
            ok("extraction_stages", ",".join(STAGES))
            ok("extraction_work_dir", str(work_dir()))
            ok("foundation_tools", str(ft))
            for name in ("ChromBERT", "HiCFoundation", "MIX-HIC"):
                path = ft / name
                if path.is_dir():
                    ok(f"foundation_{name}", str(path))
                else:
                    fail(f"foundation_{name}", f"missing {path}")
            ckpt = hic_paths()["checkpoint"]
            if ckpt.is_file():
                ok("hicfoundation_checkpoint", str(ckpt))
            else:
                fail("hicfoundation_checkpoint", f"missing {ckpt}")

            from extraction.config import chrombert_paths, mixhic_paths

            def _has_package_code(root: Path, markers: tuple[str, ...]) -> bool:
                return root.is_dir() and any((root / m).exists() for m in markers)

            cb = chrombert_paths()
            src = cb["src"]
            if _has_package_code(src, ("chrombert", "pyproject.toml", "setup.py", "setup.cfg")):
                ok("chrombert_src_dir", str(src))
            else:
                fail(
                    "chrombert_src_dir",
                    f"ChromBERT package code missing under {src} "
                    "(need chrombert/ or pyproject.toml — empty placeholder is not enough)",
                )
            for label, path in (
                ("chrombert_checkpoint", cb["checkpoint"]),
                ("chrombert_hdf5", cb["hdf5"]),
                ("chrombert_mask_tsv", cb["mask_tsv"]),
            ):
                if path.is_file():
                    ok(label, str(path))
                else:
                    fail(label, f"missing {path}")

            hic_root = ft / "HiCFoundation"
            if _has_package_code(hic_root, ("hicfoundation_model", "model", "inference.py", "pretrain.py")):
                ok("hicfoundation_src_dir", str(hic_root))
            else:
                fail(
                    "hicfoundation_src_dir",
                    f"HiCFoundation package code missing under {hic_root} "
                    "(need hicfoundation_model/ or inference.py)",
                )

            mix = mixhic_paths()
            loop = Path(mix["loop_detection"])
            if _has_package_code(loop, ("Models", "utils.py", "pretrain.py", "trainer_finetune_loop.py")):
                ok("mixhic_loop_detection", str(loop))
            else:
                fail(
                    "mixhic_loop_detection",
                    f"MIX-HIC loop_detection package code missing under {loop} "
                    "(need Models/ or utils.py — checkpoints-only placeholder fails)",
                )
            if Path(mix["checkpoint"]).is_file():
                ok("mixhic_checkpoint", str(mix["checkpoint"]))
            else:
                fail("mixhic_checkpoint", f"missing {mix['checkpoint']}")
        except Exception as e:
            fail("extraction", repr(e))

    print(json.dumps({"ok": report["ok"], "n_checks": len(report["checks"])}, indent=2))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
