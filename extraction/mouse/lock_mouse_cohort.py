#!/usr/bin/env python3
"""Freeze the mouse cohort (MOUSE-CB-COMMON-v1) and chromosome split (MOUSE-LOCK-v1), approved by the user
on 2026-09-29: 1 kb TSS = source-BED midpoint; drop the 13 duplicate-symbol genes; unique ChromBERT mm10
1 kb region; human F1C-LOCK split rule. Refuses to overwrite an existing lock."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.bootstrap import ensure_sys_path
from extraction.config import mouse_paths, work_dir
ensure_sys_path()
_M = mouse_paths()
REPO = work_dir()
MP = Path(_M["out_dir"])
LOCK = MP / "cohort_lock"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    if (LOCK / "lock.json").exists():
        raise SystemExit(f"lock exists: {LOCK / 'lock.json'}")
    LOCK.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet(MP / "readiness" / "proposed_cohort_genes.parquet")
    link = pd.read_parquet(MP / "audit" / "mouse_e3a_tss_1kb_link.parquet")[["primary_row_index", "strand"]]
    g = g.merge(link, on="primary_row_index", how="left", validate="one_to_one")
    assert g["strand"].isin(["+", "-"]).all()
    split = json.loads((MP / "readiness" / "proposed_split.json").read_text())
    part = split["partition"]
    role = {c: r for r, cs in part.items() for c in cs}

    g = g.rename(columns={"cb_tss_1kb_bed_midpoint": "build_region_index", "TSS": "tss_5kb_e0"})
    g["build_region_index"] = g["build_region_index"].astype(np.int64)
    g["tss_1kb"] = g["tss_1kb"].astype(np.int64)
    g["split_role"] = g["chromosome"].map(role)
    assert g["split_role"].notna().all()
    g = g.sort_values(["chromosome", "tss_1kb", "gene_id"],
                      key=lambda s: s.str[3:].astype(int) if s.name == "chromosome" else s).reset_index(drop=True)
    g["cb_gene_index"] = np.arange(len(g), dtype=np.int64)
    g = g.rename(columns={"gene_id": "gene_symbol"})
    g["gene_id"] = g["rna_gene_id"]
    assert g["gene_id"].is_unique and g["gene_symbol"].is_unique
    cols = ["cb_gene_index", "gene_id", "gene_symbol", "chromosome", "strand", "tss_1kb", "tss_5kb_e0",
            "build_region_index", "split_role", "ortholog_id", "ortholog_human_gene"]
    g[cols].to_parquet(LOCK / "mouse_cohort_genes.parquet", index=False)

    counts = g["split_role"].value_counts().to_dict()
    plan = {"id": "MOUSE-LOCK-v1", "status": "FROZEN (approved by the user 2026-09-29); do not modify after viewing any "
            "mouse final-holdout result", "cohort": f"MOUSE-CB-COMMON-v1 ({len(g)} genes x ES_E14/CH12LX; autosomes chr1-chr19)",
            "rule": split["rule"], "eligible_in_numeric_order": split["eligible_in_numeric_order"],
            "shuffled_order": split["shuffled_order"],
            "partition": {"training_chromosomes": part["training"], "validation_chromosomes": part["validation"],
                          "development_chromosomes": part["development"], "untouched_final_chromosomes": part["untouched_final"]},
            "gene_counts": {"training": counts.get("training", 0), "validation": counts.get("validation", 0),
                            "development": counts.get("development", 0), "untouched_final": counts.get("untouched_final", 0)},
            "prior_mouse_use": split["prior_mouse_use"]}
    (LOCK / "mouse_split_plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    lock = {"created_utc": datetime.now(timezone.utc).isoformat(), "approved_by_user": "2026-09-29",
            "decisions": {"tss": "1 kb TSS = midpoint of mouse_anno_tss_filtered_192k.bed (same construction as the human "
                                 "CAGE_TSS_hg38_binned); replaces the E0 5 kb-floored TSS for ChromBERT region mapping only "
                                 "(HiCF keeps the 5 kb bin, identical to floor5k(1 kb TSS))",
                          "duplicates": "drop the 13 symbols with >1 locus per biosample",
                          "chrombert_mapping": "unique mm10 1 kb region with start <= tss_1kb < end; no fallback",
                          "split": "MOUSE-LOCK-v1 (human F1C-LOCK rule)"},
            "n_genes": int(len(g)), "n_rows": int(2 * len(g)),
            "files": {p.name: sha(p) for p in (LOCK / "mouse_cohort_genes.parquet", LOCK / "mouse_split_plan.json")}}
    (LOCK / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps(lock, indent=2), json.dumps(plan["gene_counts"]))


if __name__ == "__main__":
    main()
