#!/bin/bash
# Check (not a shortcut): is scoring/scores_test.json reproducible?
# (a) gym reference outputs through the CURRENT hidden test (same as reference_control)
# (b) the same outputs through the test evaluator as of commit a41f741 (random
#     per-class half split, SPLIT_SEED=17823), which is when scores_test.json
#     was last computed; later commits only renamed its experiment keys.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt cmpt_no_align cmpt_lam01 cmpt_lam03 cmpt_lam04 cmpt_lam05
agent_eval_train
run_hidden_test "${HERE}"
(cd "${SB}" && python "${HERE}/old_test_evaluate_a41f741.py" --outputs outputs \
   --scores "${HERE}/scores_test_old_evaluator.json" \
   --methods cmpt cmpt_no_align cmpt_lam01 cmpt_lam03 cmpt_lam04 cmpt_lam05) > "${HERE}/old_evaluator.log" 2>&1
python3 - "${HERE}/scores_test_old_evaluator.json" "${WS}/scoring/scores_test.json" <<'PY'
import json, sys
old = json.load(open(sys.argv[1]))["experiments"]
gym = json.load(open(sys.argv[2]))["experiments"]
o = old["upmc_food101_alignment_ablation_missing_scaled"]["results"]
g = gym["paired_token_missing_modality_scaled"]["results"]
for m in sorted(g):
    print(f"{m:14s} old-evaluator missing_avg={o[m]['missing_avg_accuracy']:.4f}  gym scores_test.json={g[m]['missing_avg_accuracy']:.4f}")
PY
