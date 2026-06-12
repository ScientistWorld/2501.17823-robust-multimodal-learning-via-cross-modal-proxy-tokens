#!/bin/bash
# Held-out test-slice evaluator for the anti-shortcut gym split.
# By default it scores every method present in scoring/scores_train.json, then
# writes the complementary held-out scores to scoring/scores_test.json.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring

python eval/test/evaluate.py \
  --outputs outputs \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json \
  "$@"
