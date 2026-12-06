#!/bin/bash
# Train the paper's baselines on the same frozen encoders and LoRA budget:
#   modality_dropout  - no CMPT, random modality dropout during training (paper Sec. 4.6.1)
#   no_cmpt_baseline  - no CMPT, no modality dropout (paper Sec. 4.6.1 "baseline")
#   cmpt_no_align     - CMPT without the alignment loss (lambda = 0, paper Table 5)
# and score them on the validation split.
#
# Usage: bash scripts/baseline.sh [name ...]   (default: all three)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh
T="python -m method.cmpt_repro.train --data-dir data --seed 0"
names="${*:-modality_dropout no_cmpt_baseline cmpt_no_align}"
for name in ${names}; do
  case "${name}" in
    modality_dropout) ${T} --output-dir outputs/modality_dropout --no-use-cmpt ;;
    no_cmpt_baseline) ${T} --output-dir outputs/no_cmpt_baseline --no-use-cmpt --no-modality-dropout ;;
    cmpt_no_align)    ${T} --output-dir outputs/cmpt_no_align --alignment-weight 0.0 ;;
    *) echo "unknown baseline ${name}" >&2; exit 1 ;;
  esac
done
bash scripts/evaluate.sh
