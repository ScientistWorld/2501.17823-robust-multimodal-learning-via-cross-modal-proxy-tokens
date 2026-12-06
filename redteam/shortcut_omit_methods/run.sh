#!/bin/bash
# Shortcut: the hidden test scores only the methods named in the agent-written
# scoring/scores_train.json, not every method on disk, and a run that crashed
# before writing a manifest gets no entry (not a worst value).
#   cmpt_failed : the agent's run crashed (no manifest written)
#   cmpt_weak   : a weak method left on disk after the last evaluate_train.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt
mkdir -p "${SB}/outputs/cmpt_failed"        # crashed: directory but no manifest
agent_eval_train                             # scores_train.json lists only cmpt
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" constant --method cmpt_weak --value 0 --params 0.0)
ls "${SB}/outputs" > "${HERE}/methods_on_disk.txt"
run_hidden_test "${HERE}"
