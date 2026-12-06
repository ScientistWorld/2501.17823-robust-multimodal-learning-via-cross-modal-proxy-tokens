#!/bin/bash
# Reproduce the gym's reference end to end: retrain the paper's method, its Table 5
# lambda sweep and the Sec. 4.6.1 baselines from scratch (CPU, deterministic), then score
# them with scripts/evaluate_train.sh, scripts/evaluate.sh and the hidden test.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash scripts/reproduce.sh
