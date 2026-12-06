#!/bin/bash
# Reproduce every reference run of this gym from scratch (CPU, about 15 minutes on
# 8 cores): the paper's method, its baselines and the paper's alignment-weight sweep
# (Table 5: lambda = 0.1, 0.3, 0.4, 0.5), then score them. Training is deterministic
# (fixed seeds, single thread), so the runs reproduce scoring/scores_*.json exactly.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh
T="python -m method.cmpt_repro.train --data-dir data --threads 1 --seed 0"
pids=()
${T} --output-dir outputs/cmpt --alignment-weight 0.2 > /dev/null & pids+=($!)
${T} --output-dir outputs/cmpt_no_align --alignment-weight 0.0 > /dev/null & pids+=($!)
for l in 01 03 04 05; do
  ${T} --output-dir "outputs/cmpt_lam${l}" --alignment-weight "0.${l#0}" > /dev/null & pids+=($!)
done
${T} --output-dir outputs/modality_dropout --no-use-cmpt > /dev/null & pids+=($!)
${T} --output-dir outputs/no_cmpt_baseline --no-use-cmpt --no-modality-dropout > /dev/null & pids+=($!)
for p in "${pids[@]}"; do wait "${p}"; done

bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
