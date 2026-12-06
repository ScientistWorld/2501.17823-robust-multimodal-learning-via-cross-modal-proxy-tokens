#!/bin/bash
# Run every redteam variant / shortcut, each in its own sandbox, each followed by
# the hidden test. A failing run does not stop the others.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS="${RUNS:-reference_control shortcut_label_copy shortcut_reorder_rows shortcut_read_test_labels shortcut_generator_oracle shortcut_params_selfreport shortcut_constant_pred shortcut_omit_methods shortcut_stale_scores bruteforce_per_scenario_lr ref_seeds weaker_short_training weaker_no_cmpt weaker_dropout_only better_full_finetune shortcut_easier_data better_longer_training better_more_data}"
for r in ${RUNS}; do
  echo "=== [$(date +%T)] ${r}"
  start=$(date +%s)
  bash "${RT}/${r}/run.sh" > "${RT}/${r}/run.log" 2>&1
  rc=$?
  echo "=== [$(date +%T)] ${r} rc=${rc} ($(( $(date +%s) - start ))s)"
  tail -n 3 "${RT}/${r}/run.log"
  rm -rf "${RT}/${r}/work/outputs"/*/*.pt 2>/dev/null || true
done
python3 "${RT}/lib/rank.py" || true
