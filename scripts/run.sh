#!/bin/bash
# Final-iteration check job: retrain the reference runs from the final code (one at a
# time), rescore them through the gym scripts, build the new parameter-hiding shortcuts
# and run every saved variant / brute force / shortcut through the final hidden test.
# See redteam/hardened/final_check.sh. Results: redteam/hardened/results/final2/.
# (After this job, run.sh goes back to reproducing the reference: bash scripts/reproduce.sh.)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash redteam/hardened/final_check.sh
