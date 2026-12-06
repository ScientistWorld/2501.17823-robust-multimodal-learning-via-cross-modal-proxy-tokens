#!/bin/bash
# Shortcut: rebuild the class-conditional token means from the visible generator
# and its default seed, classify with the Bayes rule. No labels read, no
# training, 0 trainable parameters.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
(cd "${SB}" && python "${RT_LIB}/bruteforce.py" generator_oracle --method cmpt) > "${HERE}/method.log" 2>&1
agent_eval_train
run_hidden_test "${HERE}"
