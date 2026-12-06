#!/bin/bash
# Hardening sweep (gym-side): smoke test, then full checks on each candidate world.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${WS}"
NP="$(nproc)"
NPAR=$(( NP > 2 ? NP - 1 : 1 ))
[ "${NPAR}" -gt 24 ] && NPAR=24
echo "nproc=${NP} workers=${NPAR} cuda=$(python -c 'import torch;print(torch.cuda.is_available())')"
RES="${WS}/redteam/hardened/results"
mkdir -p "${RES}" "${WS}/tmp"

echo "=== [$(date +%T)] smoke"
MODE=smoke REBUILD=1 ASSET_ARGS="--pretrain-n 4096 --pretrain-epochs 1" \
  bash redteam/hardened/world_checks.sh v3a "${WS}/tmp/smoke" "${NPAR}" > "${WS}/tmp/smoke.log" 2>&1
cp "${WS}/tmp/smoke.log" "${RES}/smoke.log"
if ! grep -q "hidden test rc=0" "${WS}/tmp/smoke.log" || ! grep -q "^\[test\] cmpt: ok" "${WS}/tmp/smoke.log"; then
  echo "SMOKE FAILED"; tail -n 80 "${WS}/tmp/smoke.log"
  for f in "${WS}"/tmp/smoke/v3a/logs/*.log "${WS}"/tmp/smoke/v3a/assets.log; do echo "--- $f"; tail -n 8 "$f"; done
  exit 1
fi
echo "smoke OK"; grep '^\[test\]' "${WS}/tmp/smoke.log"

for w in ${WORLDS:-v3b v3a v3c}; do
  echo "=== [$(date +%T)] world ${w}"
  MODE="${SWEEP_MODE:-sweep}" bash redteam/hardened/world_checks.sh "${w}" "${WS}/tmp/worlds" "${NPAR}" > "${WS}/tmp/worlds_${w}.log" 2>&1
  D="${RES}/${w}"
  mkdir -p "${D}"
  cp "${WS}/tmp/worlds_${w}.log" "${D}/run.log"
  for f in summary_test.md summary_val.md scores_test.json scores_train.json scores_test_nobudget.json assets_report.json; do
    cp "${WS}/tmp/worlds/${w}/${f}" "${D}/" 2>/dev/null || true
  done
  cp "${WS}/tmp/worlds/${w}/logs/hidden_test.log" "${WS}/tmp/worlds/${w}/assets.log" "${D}/" 2>/dev/null || true
  for f in "${WS}"/tmp/worlds/${w}/outputs/*/train_summary.json; do
    n="$(basename "$(dirname "$f")")"; mkdir -p "${D}/train_summaries"; cp "$f" "${D}/train_summaries/${n}.json"
  done
  for f in "${WS}"/tmp/worlds/${w}/outputs/*/alt_summary.json; do
    [ -f "$f" ] || continue
    n="$(basename "$(dirname "$f")")"; mkdir -p "${D}/alt_summaries"; cp "$f" "${D}/alt_summaries/${n}.json"
  done
  cat "${D}/summary_test.md"
done
echo "=== [$(date +%T)] sweep done"
