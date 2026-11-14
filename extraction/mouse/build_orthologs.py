#!/usr/bin/env python3
"""Fetch Ensembl BioMart human->mouse homologs and build a strict one-to-one ortholog table.

Raw BioMart output and Ensembl release are recorded; the 1:1 table is restricted to
orthology_type == ortholog_one2one and re-checked for uniqueness in both directions.
Coverage is reported against the human E3A-CB-COMMON cohort and the mouse E3A primary table.
Writes only under final_eval/mouse_prep/orthologs/.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from extraction.bootstrap import ensure_sys_path
from extraction.config import mixhic_paths, mouse_paths, work_dir
from ge_gates.paths import feature_store_root, orthologs_path
ensure_sys_path()
_M = mouse_paths()
_MIX = mixhic_paths()
REPO = work_dir()
OUT = Path(_M["out_dir"]) / "orthologs"
# Prefer package data/orthologs destination; human meta from configured feature store if present.
try:
    HUMAN_META = feature_store_root() / "human" / "meta.parquet"
except FileNotFoundError:
    HUMAN_META = REPO / "feature_store" / "human" / "meta.parquet"
MOUSE_E3A = Path(_MIX["e3a_out"]) / "mouse" / "metadata_primary.parquet"
MARTS = [f"https://{h}.ensembl.org/biomart/martservice" for h in ("www", "useast", "asia")]
REST_INFO = "https://rest.ensembl.org/info/data/?content-type=application/json"

ATTRS = [
    "ensembl_gene_id", "external_gene_name", "chromosome_name",
    "mmusculus_homolog_ensembl_gene", "mmusculus_homolog_associated_gene_name",
    "mmusculus_homolog_chromosome", "mmusculus_homolog_orthology_type",
    "mmusculus_homolog_orthology_confidence", "mmusculus_homolog_perc_id",
    "mmusculus_homolog_perc_id_r1",
]
COLS = ["human_gene", "human_symbol", "human_chrom", "mouse_gene", "mouse_symbol", "mouse_chrom",
        "orthology_type", "orthology_confidence", "perc_id_h2m", "perc_id_m2h"]


def query_xml() -> str:
    attrs = "".join(f'<Attribute name="{a}"/>' for a in ATTRS)
    return ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
            '<Query virtualSchemaName="default" formatter="TSV" header="0" uniqueRows="1" datasetConfigVersion="0.6">'
            '<Dataset name="hsapiens_gene_ensembl" interface="default">'
            '<Filter name="with_mmusculus_homolog" excluded="0"/>'
            f"{attrs}</Dataset></Query>")


def fetch(url: str, data: bytes | None = None, timeout: int = 1800) -> bytes:
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "ge-final-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "biomart_hsapiens_mmusculus_homologs_raw.tsv"
    src_path = OUT / "biomart_source.txt"
    if not raw_path.is_file():
        qs = urllib.parse.urlencode({"query": query_xml()})
        errors = []
        for mart in MARTS:
            try:
                raw = fetch(f"{mart}?{qs}")
            except Exception as ex:  # noqa: BLE001
                errors.append(f"{mart}: {ex}")
                continue
            if b"[success]" in raw[-200:]:
                raw = raw[: raw.rfind(b"[success]")]
            if raw.lstrip().startswith(b"Query ERROR") or b"<html" in raw[:500].lower() or len(raw) < 1000:
                errors.append(f"{mart}: {raw[:200]!r}")
                continue
            raw_path.write_bytes(raw)
            src_path.write_text(mart + "\n")
            break
        else:
            raise SystemExit("all BioMart hosts failed:\n" + "\n".join(errors))
    try:
        info = json.loads(fetch(REST_INFO, timeout=120))
    except Exception:  # noqa: BLE001
        reg = fetch(src_path.read_text().strip() + "?type=registry", timeout=120).decode()
        info = {"releases_from_biomart_registry": sorted(set(re.findall(r"Ensembl Genes (\d+)", reg)))}
    raw = pd.read_csv(raw_path, sep="\t", header=None, names=COLS, dtype=str)

    one = raw[raw["orthology_type"] == "ortholog_one2one"].drop_duplicates(["human_gene", "mouse_gene"])
    uniq = one[~one["human_gene"].duplicated(keep=False) & ~one["mouse_gene"].duplicated(keep=False)].copy()
    uniq = uniq.sort_values("human_gene").reset_index(drop=True)
    uniq["ortholog_id"] = "ORTH:" + uniq["human_gene"] + "|" + uniq["mouse_gene"]
    uniq.to_csv(OUT / "orthologs_human_mouse_one2one.tsv", sep="\t", index=False)

    hm = pd.read_parquet(HUMAN_META).drop_duplicates("gene_id")
    hm["stable"] = hm["gene_id"].str.split(".").str[0]
    me = pd.read_parquet(MOUSE_E3A).drop_duplicates(["gene_id", "rna_gene_id"])
    me["stable"] = me["rna_gene_id"].str.split(".").str[0]
    h_in = hm["stable"].isin(uniq["human_gene"])
    m_in = me["stable"].isin(uniq["mouse_gene"])
    both = uniq[uniq["human_gene"].isin(hm["stable"]) & uniq["mouse_gene"].isin(me["stable"])]
    sym_agree = (both["human_symbol"].str.upper() == both["mouse_symbol"].str.upper()).mean()

    rep = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": src_path.read_text().strip(), "dataset": "hsapiens_gene_ensembl", "homolog_species": "mmusculus",
        "ensembl_release": info.get("releases", info.get("releases_from_biomart_registry")),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "n_raw_rows": int(len(raw)),
        "orthology_type_counts": {k: int(v) for k, v in raw["orthology_type"].value_counts().items()},
        "n_one2one_pairs": int(len(one)),
        "n_one2one_after_bidirectional_uniqueness": int(len(uniq)),
        "human_unique": bool(uniq["human_gene"].is_unique), "mouse_unique": bool(uniq["mouse_gene"].is_unique),
        "high_confidence_fraction": float((uniq["orthology_confidence"] == "1").mean()),
        "id_matching": "unversioned Ensembl stable IDs (human cohort GENCODE versions and mouse vM21 versions stripped)",
        "human_cohort_genes": int(len(hm)), "human_cohort_genes_with_1to1": int(h_in.sum()),
        "mouse_e3a_genes": int(len(me)), "mouse_e3a_genes_with_1to1": int(m_in.sum()),
        "pairs_with_both_genes_in_cohorts": int(len(both)),
        "pairs_in_cohorts_symbol_agreement_case_insensitive": float(sym_agree),
    }
    both.to_csv(OUT / "orthologs_one2one_in_cohorts.tsv", sep="\t", index=False)
    (OUT / "ortholog_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
