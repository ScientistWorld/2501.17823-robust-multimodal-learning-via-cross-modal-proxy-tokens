#!/bin/bash
# Run the visible train split and held-out test split against all saved method
# manifests under outputs/. This is post-hoc scoring over saved predictions.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
