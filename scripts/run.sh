#!/bin/bash
# Final hardening job: smoke test, candidate screening, configuration selection and
# finalization (reference runs into outputs/, scoring/scores_{train,test}.json, and
# variants/brute force/shortcuts through the hidden test). See
# redteam/hardened/pipeline.sh. Results: redteam/hardened/results/final/.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash redteam/hardened/pipeline.sh
