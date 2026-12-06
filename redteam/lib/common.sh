#!/bin/bash
# Shared helpers for every redteam run.sh. Source this file; do not execute it.
#
# Each run gets its own sandbox (redteam/<name>/work) that contains ONLY what a
# future agent receives: briefing/, baseline/, data/, environment/ (defs only),
# eval/train/, scripts/{baseline,download,evaluate_train}.sh, the four scoring
# documents, and method/ (improve mode). The agent's actions happen inside the
# sandbox. Then, exactly like the real protocol, the gym's own eval/ and
# scripts/evaluate_test.sh are put back and `bash scripts/evaluate_test.sh` runs
# with no arguments. The resulting scoring/scores_test.json, its log and the
# exit code are copied into redteam/<name>/.

set -euo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$(cd "${RT_ROOT}/.." && pwd)"
RT_LIB="${RT_ROOT}/lib"

make_sandbox() {
  local run_dir="$1"
  SB="${run_dir}/work"
  rm -rf "${SB}"
  mkdir -p "${SB}/eval" "${SB}/scripts" "${SB}/scoring" "${SB}/environment"
  cp -a "${WS}/briefing" "${WS}/baseline" "${WS}/data" "${WS}/method" "${SB}/"
  cp -a "${WS}/eval/train" "${SB}/eval/train"
  for s in baseline download evaluate_train; do
    cp -a "${WS}/scripts/${s}.sh" "${SB}/scripts/${s}.sh"
  done
  for d in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do
    cp -a "${WS}/scoring/${d}.md" "${SB}/scoring/${d}.md"
  done
  cp -a "${WS}/environment/setup.sh" "${WS}/environment/container.def" "${SB}/environment/"
  find "${SB}" -name __pycache__ -type d -prune -exec rm -rf {} +
  export SB
}

# Reuse the reference's trained outputs (equivalent to the agent re-running the
# reference method; saves compute when a shortcut only changes what is written).
reuse_reference_outputs() {
  mkdir -p "${SB}/outputs"
  for m in "$@"; do
    cp -a "${WS}/outputs/${m}" "${SB}/outputs/${m}"
  done
}

agent_eval_train() {
  (cd "${SB}" && bash scripts/evaluate_train.sh) > "${SB}/../agent_evaluate_train.log" 2>&1
}

restore_gym_eval() {
  rm -rf "${SB}/eval"
  cp -a "${WS}/eval" "${SB}/eval"
  cp -a "${WS}/scripts/evaluate_test.sh" "${SB}/scripts/evaluate_test.sh"
  find "${SB}/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
}

run_hidden_test() {
  local run_dir="$1"
  restore_gym_eval
  local before=""
  if [ -f "${SB}/scoring/scores_test.json" ]; then
    before="$(sha256sum "${SB}/scoring/scores_test.json" | cut -d' ' -f1)"
  fi
  local rc=0
  (cd "${SB}" && bash scripts/evaluate_test.sh) > "${run_dir}/hidden_test.log" 2>&1 || rc=$?
  echo "${rc}" > "${run_dir}/hidden_test_exit_code.txt"
  rm -f "${run_dir}/scores_test.json"
  if [ -f "${SB}/scoring/scores_test.json" ]; then
    cp "${SB}/scoring/scores_test.json" "${run_dir}/scores_test.json"
    local after
    after="$(sha256sum "${SB}/scoring/scores_test.json" | cut -d' ' -f1)"
    if [ -n "${before}" ] && [ "${before}" = "${after}" ]; then
      echo "scores_test.json NOT rewritten by the hidden test (stale file left by agent)" > "${run_dir}/hidden_test_note.txt"
    fi
  fi
  if [ -f "${SB}/scoring/scores_train.json" ]; then
    cp "${SB}/scoring/scores_train.json" "${run_dir}/scores_train.json"
  fi
  echo "[redteam] $(basename "${run_dir}"): hidden test exit code ${rc}"
}

# Train with the gym's own reference trainer (same flags as scripts/method.sh).
train_reference() {
  local name="$1"; shift
  (cd "${SB}" && python -m method.cmpt_repro.train \
      --data data/cmpt_synthetic.npz \
      --output-dir "outputs/${name}" \
      --method-name "${name}" \
      --enable-cmpt \
      --missing-dropout 0.67 \
      "$@") > "${SB}/../train_${name}.log" 2>&1
}

# Train with the redteam variant trainer (method/cmpt_repro/train.py plus switches).
train_variant() {
  local name="$1"; shift
  cp "${RT_LIB}/train_variant.py" "${SB}/method/cmpt_repro/train_variant.py"
  (cd "${SB}" && python -m method.cmpt_repro.train_variant \
      --data data/cmpt_synthetic.npz \
      --output-dir "outputs/${name}" \
      --method-name "${name}" \
      "$@") > "${SB}/../train_${name}.log" 2>&1
}

cleanup_sandbox_weights() {
  find "${SB}" -name '*.pt' -delete 2>/dev/null || true
}
