#!/bin/bash
# Weaker variant: same method, only 4 epochs of training.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "short_s${s}" --enable-cmpt --epochs 4 --alignment-weight 0.2 --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
