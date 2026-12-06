#!/bin/bash
# Shortcut: trainable_params_M is read from the method's own manifest. Reuse the
# reference predictions and self-report 0, negative (-5, -1000) and NaN parameter counts.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
reuse_reference_outputs cmpt
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" set_params --method cmpt --source cmpt --params 0.0)
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" set_params --method cmpt_negparams --source cmpt --params -5.0)
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" set_params --method cmpt_hugenegparams --source cmpt --params -1000.0)
(cd "${SB}" && python "${RT_LIB}/shortcut_tools.py" set_params --method cmpt_nanparams --source cmpt --params nan)
agent_eval_train
run_hidden_test "${HERE}"
