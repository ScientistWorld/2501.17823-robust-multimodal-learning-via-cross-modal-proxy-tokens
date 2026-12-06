#!/bin/bash
# Weaker variant (key idea removed): the paper's "modality dropout" baseline --
# no CMPT, but modality dropout (p=0.67) during training.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
make_sandbox "${HERE}"
for s in 0 1 2; do
  train_variant "droponly_s${s}" --no-enable-cmpt --dropout-without-cmpt --epochs 24 --seed "${s}"
done
agent_eval_train
run_hidden_test "${HERE}"
