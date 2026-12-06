#!/bin/bash
# Seed spread + reproduction check: retrain the reference (lambda=0.2) and the
# gym baseline (lambda=0, no alignment) with seeds 0,1,2 using the gym's own
# trainer and the flags of scripts/method.sh / scripts/baseline.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_reference "cmpt_s${s}" --epochs 24 --alignment-weight 0.2 --seed "${s}"
  train_reference "noalign_s${s}" --epochs 24 --alignment-weight 0.0 --seed "${s}"
done
cleanup_sandbox_weights
agent_eval_train
run_hidden_test "${HERE}"
