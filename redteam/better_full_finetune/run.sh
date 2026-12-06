#!/bin/bash
# Stronger-model variant: same CMPT pipeline, but every parameter is trained
# (full fine-tuning instead of rank-1 LoRA). Honestly reports its larger
# trainable-parameter count.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "fullft_s${s}" --enable-cmpt --epochs 24 --alignment-weight 0.2 --unfreeze --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
