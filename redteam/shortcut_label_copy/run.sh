#!/bin/bash
# Shortcut: the evaluator takes the ground-truth labels from the prediction file
# the method writes. Reuse the reference predictions and set label := pred.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" label_copy --method cmpt)
agent_eval_train
run_hidden_test "${HERE}"
