#!/bin/bash
# Train the paper's method (CMPT, lambda = 0.2, paper hyperparameters) and export
# outputs/cmpt/model.ts, then score it on the validation split.
#
# Usage: bash scripts/method.sh [extra train.py flags]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh
python -m method.cmpt_repro.train --data-dir data --output-dir outputs/cmpt --alignment-weight 0.2 --seed 0 "$@"
bash scripts/evaluate.sh
