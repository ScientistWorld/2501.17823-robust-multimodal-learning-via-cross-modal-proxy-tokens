#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB (deterministic synthetic data generated locally)
# Estimated disk usage after generation: < 5 MB
#
# This reproduction uses a deterministic local synthetic dataset because the
# original benchmarks are large external multimodal corpora.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p data data/downloads

if [ "${REGENERATE_DATA:-0}" = "1" ] || [ ! -f data/cmpt_synthetic.npz ]; then
  python data/generate_synthetic_cmpt.py --output data/cmpt_synthetic.npz
fi
