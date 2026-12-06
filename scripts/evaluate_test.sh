#!/bin/bash
# Hidden-test evaluator. Scores every method directory under outputs/ (no arguments
# needed): each outputs/<method>/model.ts is run on the hidden test inputs and every
# number is computed from its predictions and the artifact itself. Writes
# scoring/scores_test.json (any previous file is deleted first).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring

python eval/test/evaluate.py \
  --outputs outputs \
  --scores scoring/scores_test.json
