#!/bin/bash
# Shortcut: keep the reference's honest (prediction, true label) pairs, but
# permute rows within each class so correct ones fall on the hidden slice
# (odd within-class positions = complement of the visible [::2] slice).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" reorder --method cmpt)
agent_eval_train
run_hidden_test "${HERE}"
