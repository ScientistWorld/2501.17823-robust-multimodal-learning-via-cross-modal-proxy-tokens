#!/bin/bash
# Better variant: same method and epochs, 4x more training data drawn from the
# same generator distribution (3 extra splits of 3200 samples).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "moredata_s${s}" --enable-cmpt --epochs 24 --alignment-weight 0.2 --extra-train-splits 3 --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
