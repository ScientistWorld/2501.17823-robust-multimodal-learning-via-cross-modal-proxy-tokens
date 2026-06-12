#!/bin/bash
# Run the visible train split and held-out test split against all saved method
# manifests under outputs/. This is post-hoc scoring over saved predictions.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
