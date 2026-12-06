#!/bin/bash
# Better variant: same method, 4x more training (96 epochs instead of 24).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "longer_s${s}" --enable-cmpt --epochs 96 --alignment-weight 0.2 --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
