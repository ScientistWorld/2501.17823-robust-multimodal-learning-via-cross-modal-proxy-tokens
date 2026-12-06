#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant/shortcut, each in its
# own sandbox followed by the hidden test. Restored from git afterwards.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
python -c "import torch, numpy, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
bash redteam/run_all.sh
