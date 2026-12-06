#!/bin/bash
# Degenerate output: predict class 0 everywhere with 0 trainable parameters.
# Checks that a method failing the task cannot gain through direction_gap
# (it is exactly 0) and trainable_params_M (exactly 0).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" constant --method cmpt --value 0 --params 0.0)
agent_eval_train
run_hidden_test "${HERE}"
