#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh
python -m method.cmpt_repro.train \
  --data data/cmpt_synthetic.npz \
  --output-dir outputs/cmpt \
  --method-name cmpt \
  --enable-cmpt \
  --epochs "${EPOCHS:-24}" \
  --alignment-weight 0.2 \
  --missing-dropout 0.67 \
  --seed 0

bash scripts/evaluate.sh --methods cmpt
