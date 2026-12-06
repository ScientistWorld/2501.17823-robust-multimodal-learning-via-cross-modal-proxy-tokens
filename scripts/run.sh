#!/bin/bash
# Hardening job 1: smoke test + candidate-world sweep (reference, ablations,
# better/weaker variants, brute force, cheap baselines, shortcuts) through the
# new hidden-test evaluator. Results: redteam/hardened/results/.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash redteam/hardened/sweep.sh
