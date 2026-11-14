# Extraction upstream snapshot

Unmodified copies from `gene_exp` used to build `extraction/`.
Do not edit these files; adapt working copies under `extraction/{chrombert,hicfoundation,mixhic,mouse,lib}/`.

| Snapshot | Role |
|----------|------|
| chrombert_phase2/ | C: cohort + ChromBERT region embeddings |
| mixhic_preprocessing/ + mixhic_prediction/ | E labels/targets + MIX embeddings + E3A dataset |
| mixhic_prediction/run_e4a… + phase1_hicf/ | H: Hi-C → HiCFoundation tokens |
| mouse_prep/ | mouse C/H + orthologs + cohort lock |
| ge_hic_pred/ | HiCFoundation production extract library |
