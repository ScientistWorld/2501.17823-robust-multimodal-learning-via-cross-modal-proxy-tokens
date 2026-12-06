#!/bin/bash
# Weaker variant (key idea removed): the paper's "baseline" -- same frozen
# encoders + rank-1 LoRA + additive fusion, but no CMPT and no modality dropout.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "nocmpt_s${s}" --no-enable-cmpt --epochs 24 --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
