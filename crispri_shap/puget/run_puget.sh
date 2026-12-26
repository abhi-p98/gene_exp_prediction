#!/usr/bin/env bash
# Puget's half of the comparison: pick the scorable pairs, embed the DNA, build the Hi-C windows,
# then run the normal, CRISPRi and SHAP passes. Enformer only -- AlphaGenome and Borzoi are not
# part of this comparison.
#
# Needs the Puget workspace described in crispri_shap/puget/README.md.
# Each step writes under $PUGET_WORK/results and is resumable.
#
#   PUGET_WORK=~/puget_validation bash crispri_shap/puget/run_puget.sh
set -euo pipefail
W=${PUGET_WORK:-$HOME/puget_validation}
S=$(cd "$(dirname "$0")" && pwd)
export PUGET_WORK=$W
[ -d "$W/Puget" ] || { echo "No Puget clone at $W/Puget -- see $S/README.md"; exit 1; }
mkdir -p "$W/results" "$W/logs"

echo "=== v1  element-gene pairs Puget can score ==="
"$W/envs/Puget/bin/python" "$S/v1_jobs.py" 2>&1 | tee "$W/logs/v1_jobs.log" | tail -4

echo "=== v2  frozen Enformer embeddings (GPU, hours; resumable) ==="
"$W/envs/enformer-pytorch/bin/python" "$S/v2_embed.py" --model enformer \
    --jobs "$W/results/jobs_enformer.tsv" > "$W/logs/v2_embed.log" 2>&1
tail -2 "$W/logs/v2_embed.log"

echo "=== v3  K562 observed/expected Hi-C windows ==="
bash "$S/v3_hic.sh" 2>&1 | tee "$W/logs/v3_hic.log" | tail -3

echo "=== v4  normal + CRISPRi + Shapley ==="
"$W/envs/Puget/bin/python" "$S/v4_predict.py" --model enformer --what normal,crispri,shap \
    2>&1 | tee "$W/logs/v4_predict.log" | tail -6
echo "PUGET_DONE  CRISPRi: $W/results/crispri_enformer.tsv"
