#!/bin/bash
# Development evaluator on the visible validation split (data/cmpt_val.npz).
# Scores every method directory under outputs/ exactly like the hidden test does
# (outputs/<method>/model.ts, same metrics, same learned-parameter rules) and writes
# scoring/scores_train.json. Does not import from method/.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring

python eval/train/evaluate.py \
  --outputs outputs \
  --scores scoring/scores_train.json \
  "$@"
