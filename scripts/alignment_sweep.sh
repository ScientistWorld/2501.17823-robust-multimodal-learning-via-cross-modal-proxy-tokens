#!/bin/bash
# Run additional CMPT alignment-weight variants from the paper's Table 5.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh

for spec in "cmpt_lam01 0.1" "cmpt_lam03 0.3" "cmpt_lam04 0.4" "cmpt_lam05 0.5"; do
  set -- $spec
  method_name="$1"
  lambda="$2"
  python -m method.cmpt_repro.train \
    --data data/cmpt_synthetic.npz \
    --output-dir "outputs/${method_name}" \
    --method-name "${method_name}" \
    --enable-cmpt \
    --epochs "${EPOCHS:-24}" \
    --alignment-weight "${lambda}" \
    --missing-dropout 0.67 \
    --seed 0
done

bash scripts/evaluate.sh
