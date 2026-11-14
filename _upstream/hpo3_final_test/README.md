# HPO-3 Final Held-Out Test Evaluation

Isolated extension that retrains the **27 HPO-3 per-fold winners** with the project's locked **20 seeds** and scores the reserved final-test chromosomes.

## Protocol

- Hyperparameters: exact winning LR / weight decay / dropout from each HPO-3 study (lowest five-seed chr4 validation MSE among 100 trials).
- No additional hyperparameter tuning.
- Checkpoint selection: source-panel **chr4 validation MSE** only.
- Reported metrics: held-out **final-test** chromosomes after the 20-seed retrain.
  - Human: chr2, chr9, chr16, chr17
  - Mouse: chr2, chr3, chr16
- Target-domain mapping matches the manuscript protocol (E01 seen, E03 LOBO held-out, E04 seen, E06 cross-biosample held-out, E07 human→mouse, E08 mouse→human).
- Writes only under `hpo3_final_test/`. Does **not** modify `hpo3_per_fold/studies`, Optuna DBs, or `original_gates_v1/results`.

## Unit count

3 architectures × 9 folds × 20 seeds = **540** GPU units.

## Commands

```bash
# 1) Build / verify the 27-config catalog
python -B run.py integrity

# 2) Smoke (one unit on SLURM)
sbatch --export=ALL,HPO3_FINAL_AUTHORIZE=YES slurm/smoke.sbatch

# 3) Launch all 27 studies after smoke PASS
HPO3_FINAL_AUTHORIZE=YES bash slurm/launch_all.sh

# 4) Status / report
python -B run.py status
python -B report.py
```
