# Upstream source snapshot

Exact copies of verified implementations from `gene_exp` used to build this package.
Do not edit these files; the runnable package lives under `ge_gates/`.

| Path | Role |
|------|------|
| scalar_gated_three_modality/ | OutputGate (SG_HE_C, SG_CE_H) |
| scalar_gated_es_directional/ | LatentGate-Scalar (GES_SCALAR_C_E) |
| chrombert_phase4a/ | train_flat / train_pair, PairDS/FlatDS, CondGated head |
| phase3b/ | make_adapter, make_fusion_head |
| fe/ | feature store, folds, metrics, prediction builders |
| original_gates_v1/ | model registry + H_row15 scaling |
| hpo3_per_fold/ | cfg_patch + train_with_history |
| hpo3_final_test/ | final-test protocol + winners catalog |
