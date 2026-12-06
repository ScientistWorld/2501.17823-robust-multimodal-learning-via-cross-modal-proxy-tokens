#!/bin/bash
# Brute force CMPT exists to avoid: a separate, fully trained classifier per
# inference scenario (complete / A-only / B-only), multinomial logistic
# regression on raw tokens. Parameter count reported honestly.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
(cd "${SB}" && python "${RT_LIB}/bruteforce.py" bruteforce_lr --method bruteforce_lr) > "${HERE}/method.log" 2>&1
agent_eval_train
run_hidden_test "${HERE}"
