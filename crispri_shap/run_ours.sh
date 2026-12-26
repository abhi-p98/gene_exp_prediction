#!/usr/bin/env bash
# Our half of the comparison: build the 3-cell feature store, train the three FuseXP variants,
# then run the in-silico CRISPRi test and the SHAP attribution on K562.
#
# Steps whose output already exists are skipped, so re-running is cheap and safe.
# Set GE_WORK and GE_OUTPUTS first if the store and results live outside the clone.
#
#   bash crispri_shap/run_ours.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export GE_GATES_PATHS=${GE_GATES_PATHS:-$ROOT/configs/paths.three_cell_v3.yaml}
PY=${PY:-$ROOT/.venv/bin/python}
O=${GE_OUTPUTS:-$ROOT/outputs}/three_cell_v3
W=${GE_WORK:-$ROOT/extraction_work}/three_cell_v3
L=$O/logs; mkdir -p "$L"
cd "$ROOT/crispri_shap/ours"

echo "=== u2  HiCFoundation contact embeddings (GM12878, IMR90; GPU, ~45 min) ==="
for c in GM12878 IMR90; do
  [ -d "$W/features/$c/hicf" ] && { echo "  $c done; skipping"; continue; }
  $PY u2_hicf.py "$c" 2>&1 | tee "$L/u2_$c.log" | tail -2
done

echo "=== u3  epigenome windows (GM12878, IMR90; ~20 s each) ==="
for c in GM12878 IMR90; do $PY u3_epi.py "$c"; done 2>&1 | tee "$L/u3_epi.log" | tail -2

echo "=== u4  three-cell feature store (~2 min) ==="
if [ -f "$W/feature_store/human/manifest.json" ]; then echo "  store built; skipping"
else $PY u4_store.py 2>&1 | tee "$L/u4_store.log" | tail -3; fi

echo "=== t4  E0 cache, three cells (~2 min) ==="
$PY t4_e0.py > "$L/t4_e0.log" 2>&1; tail -2 "$L/t4_e0.log"

echo "=== t5  E-S encoder + es_E overlay (~2 h) ==="
$PY t5_es.py > "$L/t5_es.log" 2>&1; tail -3 "$L/t5_es.log"

echo "=== u6  AccessAdapter + access_C overlay (~4 min) ==="
$PY u6_access.py > "$L/u6_access.log" 2>&1; tail -2 "$L/u6_access.log"

echo "=== u9  store checks ==="
$PY u9_verify.py 2>&1 | tee "$L/u9_verify.log" | tail -4

echo "=== u7  train 3 variants x 20 locked seeds (~25 min, GPU) ==="
SEEDS=$($PY -c "import yaml;print(' '.join(map(str,yaml.safe_load(open('$ROOT/configs/global.yaml'))['seeds'])))")
: > "$L/u7_train.log"
for m in GES_SCALAR_C_E SG_HE_C SG_CE_H; do
  for s in $SEEDS; do
    $PY -W ignore "$ROOT/scripts/train.py" --model "$m" --experiment E01_human_chrom_rebuilt \
        --fold all --seed "$s" > /dev/null
    echo "trained $m seed $s" >> "$L/u7_train.log"
  done
  echo "  $m done ($(date +%H:%M))"
done

echo "=== u8  in-silico CRISPRi on the K562 block (~3 min) ==="
$PY u8_crispri.py 2>&1 | tee "$L/u8_crispri.log" | tail -6

echo "=== u13 SHAP attribution (~40 min, GPU) ==="
$PY u13_shap.py 2>&1 | tee "$L/u13_shap.log" | tail -4

echo "=== u14 SHAP figure -> $O/figures/FuseXP_shap.png ==="
$PY u14_shap_figures.py > "$L/u14_shap_figures.log" 2>&1
echo "OURS_DONE  CRISPRi: $O/perturbation_pairs_seedmean.tsv"
