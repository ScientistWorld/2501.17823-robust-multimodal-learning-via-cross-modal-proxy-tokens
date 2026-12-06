#!/bin/bash
# TEMPORARY (redteam iteration): follow-up redteam runs. Restored from git afterwards.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
RUNS="reference_stale_check shortcut_params_selfreport" bash redteam/run_all.sh
