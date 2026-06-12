#!/bin/bash
# Visible train-slice evaluator for the anti-shortcut gym split.
# Reads method manifests and prediction artifacts under outputs/ and writes
# scoring/scores_train.json. Does not import from method/.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --outputs outputs \
  --scores scoring/scores_train.json \
  "$@"
