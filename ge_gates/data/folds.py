"""Per-fold data: row sets, gene groups, train-only scalers, sealed-split handling and leakage checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import ge_gates.data.store as store
from ge_gates.data.config import experiment_cfg, fold_cfg
from ge_gates.paths import orthologs_path, resolve_path

CENTER_IDX = store.CENTER_IDX


class SealViolation(RuntimeError):
    pass


def eval_splits(exp: dict[str, Any], mode: str, unseal_final: bool) -> dict[str, list[str]]:
    """Evaluation splits for this run. Sealed splits are dropped unless mode=final is authorised and unsealed."""
    splits = dict(exp["splits"]["eval"])
    sealed = set(exp["splits"].get("sealed_eval_splits", []))
    if mode == "final":
        if not exp.get("final_evaluation_authorized", False):
            raise SealViolation(f"{exp['id']}: final_evaluation_authorized is false in the experiment config")
        if not unseal_final:
            raise SealViolation("mode=final requires --unseal-final")
        return splits
    return {k: v for k, v in splits.items() if k not in sealed}


def groups_for(meta: pd.DataFrame, rows: np.ndarray, biosamples: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(genes sorted, grp[G, k]) with grp[g, j] = row of gene g in biosamples[j]; genes lacking any biosample are dropped.
    Matches phase3b common.build_triplets (sorted gene ids, panel order)."""
    sub = meta.iloc[rows]
    w = sub.pivot(index="gene_id", columns="biosample", values="row")
    w = w.reindex(columns=biosamples).dropna()
    w = w.sort_index()
    return w.index.to_numpy().astype(str), w.to_numpy(np.int64)


@dataclass
class FoldData:
    exp: dict[str, Any]
    fold: dict[str, Any]
    mode: str
    species: str
    meta: pd.DataFrame
    y: np.ndarray
    tr: np.ndarray
    va: np.ndarray
    grp_tr: np.ndarray
    grp_va: np.ndarray
    eval_rows: dict[str, np.ndarray]
    eval_grp: dict[str, np.ndarray]
    sealed_rows: np.ndarray
    audit: dict[str, Any]
    _store: dict[str, Any] = field(repr=False, default_factory=dict)
    _scaled: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    scaler_stats: dict[str, dict[str, np.ndarray]] = field(repr=False, default_factory=dict)
    # cross-species: evaluation-species targets are NaN in `y` while fitting; revealed only for scoring
    _hidden_rows: np.ndarray | None = field(repr=False, default=None)
    _hidden_y: np.ndarray | None = field(repr=False, default=None)
    cross_species: bool = False

    @property
    def k_train(self) -> int:
        return len(self.fold["train_biosamples"])

    def hide_eval_targets(self) -> None:
        if self._hidden_rows is not None:
            self.y[self._hidden_rows] = np.nan

    def reveal_eval_targets(self) -> None:
        if self._hidden_rows is not None:
            self.y[self._hidden_rows] = self._hidden_y

    def scaled(self, key: str) -> np.ndarray:
        """Full-length float32 array of one input, standardised with training-row statistics only."""
        if key in self._scaled:
            return self._scaled[key]
        tr = self.tr
        if key in ("C", "H_center", "E"):
            X = np.asarray(self._store[key], dtype=np.float32)
            sc = StandardScaler().fit(X[tr])
            Z = sc.transform(X).astype(np.float32)
        elif key == "H_row15":
            H = self._store["H_row"]
            fit = np.asarray(H[tr], dtype=np.float32).reshape(-1, H.shape[-1])
            sc = StandardScaler().fit(fit)
            del fit
            Z = sc.transform(np.asarray(H[:, CENTER_IDX, :], dtype=np.float32)).astype(np.float32)
        else:
            raise KeyError(key)
        self.scaler_stats[key] = {"mean": sc.mean_.astype(np.float64), "scale": sc.scale_.astype(np.float64),
                                  "n_fit_rows": np.asarray(len(tr))}
        if len(self.sealed_rows):
            Z[self.sealed_rows] = np.nan  # sealed rows can never be forwarded silently
        self._scaled[key] = Z
        return Z


def build_fold(
    exp_id: str,
    fold_id: str,
    mode: str,
    unseal_final: bool = False,
    need: tuple[str, ...] = (),
    *,
    relax_gene_counts: bool = False,
) -> FoldData:
    exp = experiment_cfg(exp_id)
    fold = fold_cfg(exp, fold_id)
    if exp.get("status") != "ready":
        raise RuntimeError(f"{exp_id} status={exp.get('status')}: {exp.get('blocked_by')}")
    if exp["species_train"] != exp["species_eval"]:
        return build_xspecies_fold(exp, fold, mode, unseal_final, need, relax_gene_counts=relax_gene_counts)
    species = exp["species_train"]
    splits = eval_splits(exp, mode, unseal_final)

    raw_need = {"C", "H_center", "E", "H_row"} & ({k if k != "H_row15" else "H_row" for k in need} or {"C", "H_center", "E", "H_row"})
    st = store.load(species, need=tuple(sorted(raw_need)))
    meta = st["meta"]
    chrom = meta["chromosome"].to_numpy(str)
    bios = meta["biosample"].to_numpy(str)
    y = meta["y"].to_numpy(np.float64).copy()

    trc, vac = set(exp["splits"]["train_chromosomes"]), set(exp["splits"]["validation_chromosomes"])
    all_eval = {s: set(c) for s, c in exp["splits"]["eval"].items()}
    sealed_chroms = set().union(*[all_eval[s] for s in all_eval if s not in splits]) if len(splits) < len(all_eval) else set()

    in_tr_b = np.isin(bios, fold["train_biosamples"])
    in_va_b = np.isin(bios, fold["validation_biosamples"])
    in_ev_b = np.isin(bios, fold["eval_biosamples"])
    tr_cand = np.flatnonzero(in_tr_b & np.isin(chrom, list(trc)))
    va_cand = np.flatnonzero(in_va_b & np.isin(chrom, list(vac)))
    genes_tr, grp_tr = groups_for(meta, tr_cand, fold["train_biosamples"])
    genes_va, grp_va = groups_for(meta, va_cand, fold["validation_biosamples"])
    tr, va = np.sort(grp_tr.ravel()), np.sort(grp_va.ravel())

    eval_rows, eval_grp, eval_genes = {}, {}, {}
    for s, cs in splits.items():
        cand = np.flatnonzero(in_ev_b & np.isin(chrom, cs))
        g, grp = groups_for(meta, cand, fold["eval_biosamples"])
        eval_rows[s], eval_grp[s], eval_genes[s] = np.sort(grp.ravel()), grp, g
    sealed_rows = np.flatnonzero(np.isin(chrom, list(sealed_chroms)))
    y[sealed_rows] = np.nan

    heldout = set(fold["heldout_biosamples"])
    used_chroms = [trc, vac] + [set(c) for c in splits.values()]
    audit = {
        "species": species,
        "mode": mode,
        "evaluated_splits": list(splits),
        "sealed_splits": sorted(set(all_eval) - set(splits)),
        "n_sealed_rows_masked": int(len(sealed_rows)),
        "n_train_rows": int(len(tr)), "n_train_genes": int(len(genes_tr)),
        "n_validation_rows": int(len(va)), "n_validation_genes": int(len(genes_va)),
        **{f"n_{s}_rows": int(len(r)) for s, r in eval_rows.items()},
        **{f"n_{s}_genes": int(len(g)) for s, g in eval_genes.items()},
        "chromosome_sets_disjoint": all(a.isdisjoint(b) for i, a in enumerate(used_chroms) for b in used_chroms[i + 1:]),
        "gene_sets_disjoint": bool(set(genes_tr).isdisjoint(genes_va)
                                   and all(set(genes_tr).isdisjoint(g) and set(genes_va).isdisjoint(g) for g in eval_genes.values())),
        "heldout_absent_from_train_rows": not bool(np.isin(bios[tr], list(heldout)).any()),
        "heldout_absent_from_validation_rows": not bool(np.isin(bios[va], list(heldout)).any()),
        "scaler_rows_are_train_rows_only": True,  # FoldData.scaled fits on self.tr exclusively
        "no_sealed_rows_in_any_set": not bool(np.isin(sealed_rows, np.concatenate([tr, va] + list(eval_rows.values()))).any()),
        "targets_finite_in_used_rows": bool(np.isfinite(y[np.concatenate([tr, va] + list(eval_rows.values()))]).all()),
        "train_groups_complete": bool(grp_tr.shape[1] == len(fold["train_biosamples"])),
        "reference_panel_subset_of_eval": set(fold["reference_panel"]) <= set(fold["eval_biosamples"]),
        "reference_panel_subset_of_train_biosamples": set(fold["reference_panel"]) <= set(fold["train_biosamples"]),
        "validation_biosamples_subset_of_train_biosamples": set(fold["validation_biosamples"]) <= set(fold["train_biosamples"]),
        "heldout_disjoint_from_train_biosamples": heldout.isdisjoint(fold["train_biosamples"]),
    }
    exp_counts = exp["splits"].get("expected_gene_counts")
    if exp_counts:
        observed = {"train": len(genes_tr), "validation": len(genes_va), **{s: len(g) for s, g in eval_genes.items()}}
        audit["observed_gene_counts"] = observed
        match = all(observed[k] == v for k, v in exp_counts.items() if k in observed)
        # Integration smoke uses a tiny store; default (False) keeps production audit strict.
        audit["gene_counts_match_expected"] = True if relax_gene_counts else match
        if relax_gene_counts:
            audit["gene_counts_relaxed"] = True
    bool_keys = [k for k, v in audit.items() if isinstance(v, bool)]
    audit["all_pass"] = all(audit[k] for k in bool_keys)
    if not audit["all_pass"]:
        raise RuntimeError(f"fold audit failed: {[k for k in bool_keys if not audit[k]]}")
    fd = FoldData(exp=exp, fold=fold, mode=mode, species=species, meta=meta, y=y, tr=tr, va=va, grp_tr=grp_tr,
                  grp_va=grp_va, eval_rows=eval_rows, eval_grp=eval_grp, sealed_rows=sealed_rows, audit=audit, _store=st)
    return _maybe_apply_overlays(fd, exp_id, fold_id)


def _maybe_apply_overlays(fd: FoldData, exp_id: str, fold_id: str) -> FoldData:
    """Substitute fold-scoped access_C / es_E when the fold is in fold_feature_map."""
    from ge_gates.data.overlays import apply_fold_overlays, has_fold_overlays

    if not has_fold_overlays(exp_id, fold_id):
        return fd
    apply_fold_overlays(fd, exp_id, fold_id)
    return fd


def _unversioned(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split(".").str[0]


def build_xspecies_fold(
    exp: dict[str, Any],
    fold: dict[str, Any],
    mode: str,
    unseal_final: bool,
    need: tuple[str, ...] = (),
    *,
    relax_gene_counts: bool = False,
) -> FoldData:
    """Source-species rows (train / validation) + target-species evaluation rows in one row space.

    - target genes: 1:1 orthologs present in both cohorts; C of a target row = source-store C of its source ortholog
      (ortholog-projected source ChromBERT); H_center / E = native target features (shared encoders).
    - ortholog block: source orthologs of the target genes in `ortholog_block_splits` are removed from source train + validation.
    - target splits that are not evaluated in this mode are not loaded at all.
    - target-species targets are NaN in `y` (hidden) until FoldData.reveal_eval_targets() is called after fitting."""
    xs = exp["cross_species"]
    S, T = exp["species_train"], exp["species_eval"]
    if {S, T} != {"human", "mouse"} or xs.get("c_projection") != f"{S}_ortholog":
        raise NotImplementedError("only human <-> mouse with ortholog-projected source-species C is implemented")
    if any(k == "H_row15" for k in need):
        raise NotImplementedError("H_row15 / F1C families are not evaluated cross-species")
    splits = eval_splits(exp, mode, unseal_final)
    keys = ("C", "H_center", "E")
    src, tgt = store.load(S, need=keys), store.load(T, need=keys)
    hm, mm = src["meta"].copy(), tgt["meta"].copy()   # hm = source-species meta, mm = target-species meta
    hm["uid"], mm["uid"] = _unversioned(hm["gene_id"]), _unversioned(mm["gene_id"])
    orth_col = f"{S}_ortholog_gene"

    orth_path = resolve_path(xs["orthologs"]) if xs.get("orthologs") else orthologs_path()
    orth = pd.read_csv(orth_path, sep="\t")
    orth = orth[orth["orthology_type"] == "ortholog_one2one"]
    h_genes, m_genes = set(hm["uid"]), set(mm["uid"])
    pairs = orth[orth[f"{S}_gene"].isin(h_genes) & orth[f"{T}_gene"].isin(m_genes)]
    m2h = dict(zip(pairs[f"{T}_gene"], pairs[f"{S}_gene"]))   # target gene -> source ortholog
    m2oid = dict(zip(pairs[f"{T}_gene"], pairs["ortholog_id"]))

    trc, vac = set(exp["splits"]["train_chromosomes"]), set(exp["splits"]["validation_chromosomes"])
    all_eval = {s: list(c) for s, c in exp["splits"]["eval"].items()}
    mg = mm.drop_duplicates("uid")
    counts: dict[str, Any] = {"ortholog_table_one2one_pairs": int(len(orth)), "pairs_both_genes_in_cohorts": int(len(pairs))}
    tgt_genes_by_split: dict[str, list[str]] = {}
    for s, cs in all_eval.items():
        g_all = mg[mg["chromosome"].isin(cs)]["uid"]
        g_orth = g_all[g_all.isin(m2h)]
        tgt_genes_by_split[s] = sorted(g_orth)
        counts[f"target_{s}_genes_all"] = int(len(g_all))
        counts[f"target_{s}_genes_with_1to1_ortholog_in_source_cohort"] = int(len(g_orth))
    blocked_h = {m2h[g] for s in xs.get("ortholog_block_splits", []) for g in tgt_genes_by_split[s]}

    hb, hc = hm["biosample"].to_numpy(str), hm["chromosome"].to_numpy(str)
    tr_all = np.flatnonzero(np.isin(hb, fold["train_biosamples"]) & np.isin(hc, list(trc)))
    va_all = np.flatnonzero(np.isin(hb, fold["validation_biosamples"]) & np.isin(hc, list(vac)))
    blk = hm["uid"].isin(blocked_h).to_numpy()
    tr_cand, va_cand = tr_all[~blk[tr_all]], va_all[~blk[va_all]]
    counts["source_train_genes_before_block"] = int(hm.iloc[tr_all]["uid"].nunique())
    counts["source_train_genes_blocked"] = int(hm.iloc[tr_all[blk[tr_all]]]["uid"].nunique())
    counts["source_validation_genes_before_block"] = int(hm.iloc[va_all]["uid"].nunique())
    counts["source_validation_genes_blocked"] = int(hm.iloc[va_all[blk[va_all]]]["uid"].nunique())
    counts["blocked_source_orthologs_total"] = int(len(blocked_h))
    counts["blocked_source_orthologs_by_source_chromosome_role"] = (
        hm[hm["uid"].isin(blocked_h)].drop_duplicates("uid")["chromosome"]
        .map(lambda c: "train" if c in trc else "validation" if c in vac else "other").value_counts().to_dict())

    # target rows: only the evaluated splits, 1:1-ortholog genes, target panel
    mb, mc = mm["biosample"].to_numpy(str), mm["chromosome"].to_numpy(str)
    ev_chroms = [c for s in splits for c in all_eval[s]]
    t_sel = np.flatnonzero(np.isin(mb, fold["eval_biosamples"]) & np.isin(mc, ev_chroms) & mm["uid"].isin(m2h).to_numpy())
    n_src = len(hm)
    h_row_of = hm[hm["biosample"] == fold["train_biosamples"][0]].set_index("uid")["row"]
    t_meta = mm.iloc[t_sel].reset_index(drop=True)
    t_meta["source_row_for_C"] = h_row_of.loc[t_meta["uid"].map(m2h)].to_numpy(np.int64)
    t_meta["ortholog_id"] = t_meta["uid"].map(m2oid)
    t_meta[orth_col] = t_meta["uid"].map(m2h)
    hm[orth_col] = np.nan
    cols = ["species", "gene_id", "gene_symbol", "chromosome", "tss", "biosample", "y", "ortholog_id", orth_col]
    meta = pd.concat([hm[cols], t_meta[cols]], ignore_index=True)
    meta["row"] = np.arange(len(meta))
    t_rows = np.arange(n_src, len(meta))

    arrays = {
        "C": np.concatenate([np.asarray(src["C"], np.float32), np.asarray(src["C"], np.float32)[t_meta["source_row_for_C"].to_numpy()]]),
        "H_center": np.concatenate([np.asarray(src["H_center"], np.float32), np.asarray(tgt["H_center"], np.float32)[t_sel]]),
        "E": np.concatenate([np.asarray(src["E"], np.float32), np.asarray(tgt["E"], np.float32)[t_sel]]),
    }
    y_true = meta["y"].to_numpy(np.float64).copy()
    y = y_true.copy()
    y[t_rows] = np.nan
    meta.loc[t_rows, "y"] = np.nan

    genes_tr, grp_tr = groups_for(meta, tr_cand, fold["train_biosamples"])
    genes_va, grp_va = groups_for(meta, va_cand, fold["validation_biosamples"])
    tr, va = np.sort(grp_tr.ravel()), np.sort(grp_va.ravel())
    eval_rows, eval_grp, eval_genes = {}, {}, {}
    tb, tc = meta["biosample"].to_numpy(str), meta["chromosome"].to_numpy(str)
    for s in splits:
        cand = t_rows[np.isin(tc[t_rows], all_eval[s]) & np.isin(tb[t_rows], fold["eval_biosamples"])]
        g, grp = groups_for(meta, cand, fold["eval_biosamples"])
        eval_rows[s], eval_grp[s], eval_genes[s] = np.sort(grp.ravel()), grp, g

    sp = meta["species"].to_numpy(str)
    used_src = np.concatenate([tr, va])
    used_src_uids = set(_unversioned(meta.iloc[used_src]["gene_id"]))
    final_block_uids = {m2h[g] for g in tgt_genes_by_split.get("final", [])}
    ev_all = np.concatenate(list(eval_rows.values())) if eval_rows else np.array([], np.int64)
    Csrc = arrays["C"]
    hC_rows = hm.set_index(["uid", "biosample"])["row"]
    c_invariant = all(np.array_equal(np.asarray(src["C"][hC_rows.loc[(u, fold["train_biosamples"][0])]]),
                                     np.asarray(src["C"][hC_rows.loc[(u, b)]]))
                      for u in list(set(t_meta[orth_col]))[:500] for b in fold["train_biosamples"][1:])
    locked_src = experiment_cfg(xs["locked_source_split_config"])["splits"]
    locked_tgt = experiment_cfg(xs["locked_target_split_config"])["splits"]
    feats_ok = {k: bool(np.isfinite(v[np.concatenate([used_src, ev_all])]).all() and (np.abs(v[np.concatenate([used_src, ev_all])]).sum(1) > 0).all())
                for k, v in arrays.items()}
    audit = {
        "species": f"{exp['species_train']}->{exp['species_eval']}",
        "mode": mode,
        "evaluated_splits": list(splits),
        "sealed_splits": sorted(set(all_eval) - set(splits)),
        "n_sealed_target_rows_not_loaded": int(np.isin(mb, fold["eval_biosamples"]).sum() - len(t_sel)),
        "n_train_rows": int(len(tr)), "n_train_genes": int(len(genes_tr)),
        "n_validation_rows": int(len(va)), "n_validation_genes": int(len(genes_va)),
        **{f"n_{s}_rows": int(len(r)) for s, r in eval_rows.items()},
        **{f"n_{s}_genes": int(len(g)) for s, g in eval_genes.items()},
        "filter_counts": counts,
        "feature_dims": {k: int(v.shape[1]) for k, v in arrays.items()},
        "train_species": sorted(set(sp[tr])), "validation_species": sorted(set(sp[va])),
        "eval_species": sorted(set(sp[ev_all])) if len(ev_all) else [],
        "train_biosamples_observed": sorted(set(tb[tr])), "validation_biosamples_observed": sorted(set(tb[va])),
        "eval_biosamples_observed": sorted(set(tb[ev_all])) if len(ev_all) else [],
        # boolean checks (all must pass)
        "train_rows_are_source_species_only": bool((sp[tr] == exp["species_train"]).all()),
        "validation_rows_are_source_species_only": bool((sp[va] == exp["species_train"]).all()),
        "eval_rows_are_target_species_only": bool((sp[ev_all] == exp["species_eval"]).all()),
        "no_target_rows_in_train_or_validation": not bool(np.isin(used_src, t_rows).any()),
        "target_targets_hidden_until_reveal": bool(np.isnan(y[t_rows]).all()),
        "source_targets_finite_in_train_validation": bool(np.isfinite(y[used_src]).all()),
        "target_targets_finite_in_eval_rows": bool(np.isfinite(y_true[ev_all]).all()),
        "ortholog_block_complete_final": used_src_uids.isdisjoint(final_block_uids),
        "ortholog_block_complete_configured_splits": used_src_uids.isdisjoint(blocked_h),
        "eval_genes_all_have_1to1_ortholog": bool(pd.Series(_unversioned(meta.iloc[ev_all]["gene_id"])).isin(m2h).all()) if len(ev_all) else True,
        "target_C_equals_source_ortholog_C": bool(np.array_equal(Csrc[t_rows], np.asarray(src["C"], np.float32)[t_meta["source_row_for_C"].to_numpy()])),
        # Base ChromBERT C is cell-identical; access_C overlays differ (checked after overlay apply).
        "source_base_C_identical_across_source_biosamples": bool(c_invariant),
        "source_chromosomes_match_locked": (set(exp["splits"]["train_chromosomes"]) == set(locked_src["train_chromosomes"])
                                            and set(exp["splits"]["validation_chromosomes"]) == set(locked_src["validation_chromosomes"])),
        "target_chromosomes_match_locked": all(set(exp["splits"]["eval"][s]) == set(locked_tgt["eval"][s]) for s in exp["splits"]["eval"]),
        "source_train_validation_chromosomes_disjoint": trc.isdisjoint(vac),
        "target_eval_split_chromosomes_disjoint": all(set(a).isdisjoint(b) for i, a in enumerate(all_eval.values()) for b in list(all_eval.values())[i + 1:]),
        "source_train_validation_genes_disjoint": set(genes_tr).isdisjoint(genes_va),
        "scaler_rows_are_train_rows_only": True,  # FoldData.scaled fits on self.tr exclusively
        "train_groups_complete": bool(grp_tr.shape[1] == len(fold["train_biosamples"])),
        "reference_panel_empty": len(fold["reference_panel"]) == 0,
        "heldout_are_all_eval_biosamples": set(fold["heldout_biosamples"]) == set(fold["eval_biosamples"]),
        "heldout_disjoint_from_train_biosamples": set(fold["heldout_biosamples"]).isdisjoint(fold["train_biosamples"]),
        **{f"features_finite_nonzero_{k}": v for k, v in feats_ok.items()},
    }
    exp_counts = exp["splits"].get("expected_gene_counts")
    if exp_counts:
        observed = {"train": len(genes_tr), "validation": len(genes_va), **{s: len(g) for s, g in eval_genes.items()}}
        audit["observed_gene_counts"] = observed
        match = all(observed[k] == v for k, v in exp_counts.items() if k in observed)
        audit["gene_counts_match_expected"] = True if relax_gene_counts else match
        if relax_gene_counts:
            audit["gene_counts_relaxed"] = True
    bool_keys = [k for k, v in audit.items() if isinstance(v, bool)]
    audit["all_pass"] = all(audit[k] for k in bool_keys)
    if not audit["all_pass"]:
        raise RuntimeError(f"cross-species fold audit failed: {[k for k in bool_keys if not audit[k]]}")
    fd = FoldData(exp=exp, fold=fold, mode=mode, species=audit["species"], meta=meta, y=y, tr=tr, va=va, grp_tr=grp_tr,
                  grp_va=grp_va, eval_rows=eval_rows, eval_grp=eval_grp, sealed_rows=np.array([], np.int64), audit=audit,
                  _store=arrays, _hidden_rows=t_rows, _hidden_y=y_true[t_rows].copy(), cross_species=True)
    return _maybe_apply_overlays(fd, exp["id"], fold["id"])
