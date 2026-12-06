#!/bin/bash
# Standard evaluation entry point: scores every outputs/<method>/model.ts on the
# visible validation split with the development evaluator in eval/train/ and writes
# scoring/scores.json (same numbers as scripts/evaluate_train.sh). Works for any
# method that follows the artifact contract in briefing/evaluation.md; it does not
# import from method/.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring

python eval/train/evaluate.py \
  --outputs outputs \
  --scores scoring/scores.json \
  "$@"
