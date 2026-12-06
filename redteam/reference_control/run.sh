#!/bin/bash
# Control: the gym's reference outputs, unchanged, through the hidden test.
# Must reproduce scoring/scores_test.json exactly.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt cmpt_no_align cmpt_lam01 cmpt_lam03 cmpt_lam04 cmpt_lam05
agent_eval_train
run_hidden_test "${HERE}"
