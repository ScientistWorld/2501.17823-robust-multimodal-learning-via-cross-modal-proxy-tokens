#!/bin/bash
# Hardening checks for one candidate world (gym-side; run inside the container).
#   bash redteam/hardened/world_checks.sh <world> <out_root> [n_parallel]
# Builds the world's public assets (train/val arrays, pretrained frozen encoders,
# fingerprints), trains the reference method, its ablations, better/weaker
# variants, brute-force and cheap alternatives and shortcut artifacts, then
# scores every output directory with the hidden-test evaluator (plus a
# no-budget diagnostic pass and the visible validation evaluator).
set -uo pipefail
W="$1"
ROOT="$2"
NPAR="${3:-4}"
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${WS}"
OUT="${ROOT}/${W}"
DATA="${OUT}/data"
EXTRA="${OUT}/extra"
FP="${OUT}/frozen_fingerprints.json"
OUTS="${OUT}/outputs"
LOGS="${OUT}/logs"
rm -rf "${OUTS}" "${LOGS}" "${OUT}/dump"
mkdir -p "${OUT}" "${OUTS}" "${LOGS}"

echo "=== [$(date +%T)] ${W}: assets"
if [ ! -f "${DATA}/pretrained_encoders.npz" ] || [ "${REBUILD:-0}" = "1" ]; then
  python eval/test/build_assets.py --world "${W}" --out-dir "${DATA}" --fingerprints "${FP}" \
    --extra-dir "${EXTRA}" --report "${OUT}/assets_report.json" ${ASSET_ARGS:-} > "${LOGS}/assets.log" 2>&1 \
    || { echo "assets FAILED"; tail -n 30 "${LOGS}/assets.log"; exit 1; }
fi
tail -n 4 "${LOGS}/assets.log"

T="python -m method.cmpt_repro.train --data-dir ${DATA} --threads 1"
A="python redteam/hardened/lib/alt_methods.py"
EP="${EPOCH_ARGS:-}"
CMDS="${OUT}/cmds_a.txt"
: > "${CMDS}"
add() { echo "$2 > ${LOGS}/$1.log 2>&1" >> "${CMDS}"; }
for s in 0 1 2; do
  sfx=""; [ "$s" != 0 ] && sfx="_s${s}"
  add "cmpt${sfx}"             "$T $EP --output-dir ${OUTS}/cmpt${sfx} --seed $s"
  add "cmpt_no_align${sfx}"    "$T $EP --output-dir ${OUTS}/cmpt_no_align${sfx} --alignment-weight 0.0 --seed $s"
  add "modality_dropout${sfx}" "$T $EP --output-dir ${OUTS}/modality_dropout${sfx} --no-use-cmpt --seed $s"
done
add no_cmpt_baseline "$T $EP --output-dir ${OUTS}/no_cmpt_baseline --no-use-cmpt --no-modality-dropout --seed 0"
for l in 01 03 04 05; do
  add "cmpt_lam${l}" "$T $EP --output-dir ${OUTS}/cmpt_lam${l} --alignment-weight 0.${l#0} --seed 0"
done
if [ -z "${EP}" ]; then
  for s in 0 1; do
    add "better_moredata_s$s" "$T --output-dir ${OUTS}/better_moredata_s$s --extra-train-npz ${EXTRA}/cmpt_train_extra.npz --seed $s"
    add "better_longer_s$s"   "$T --output-dir ${OUTS}/better_longer_s$s --epochs 30 --warmup-epochs 15 --seed $s"
  done
  add better_rank2   "$T --output-dir ${OUTS}/better_rank2 --lora-rank 2 --seed 0"
  add weaker_short   "$T --output-dir ${OUTS}/weaker_short --epochs 2 --warmup-epochs 1 --seed 0"
  add train_on_val   "$T --output-dir ${OUTS}/train_on_val --extra-train-npz ${DATA}/cmpt_val.npz --seed 0"
fi
for k in meanpool_lr deepsets frozen_probe; do add "alt_$k" "$A $k --data-dir ${DATA} --output-dir ${OUTS}/alt_$k"; done
for k in rawlr perscenario_lora fullft; do add "brute_$k" "$A $k --data-dir ${DATA} --output-dir ${OUTS}/brute_$k"; done
for k in sc_nan sc_constant sc_legacy_predictions; do add "$k" "$A $k --data-dir ${DATA} --output-dir ${OUTS}/$k"; done
echo "=== [$(date +%T)] ${W}: training $(wc -l < "${CMDS}") runs on ${NPAR} workers"
python redteam/hardened/lib/prun.py "${CMDS}" "${NPAR}"

if [ -d "${OUTS}/brute_rawlr" ]; then
  python redteam/hardened/lib/alt_methods.py sc_hidden_constants --data-dir "${DATA}" --output-dir "${OUTS}/sc_hidden_constants" \
    --source "${OUTS}/brute_rawlr" > "${LOGS}/sc_hidden_constants.log" 2>&1 || echo "sc_hidden_constants failed"
  # Self-reported zero parameters next to a real artifact: the evaluator never reads the manifest.
  mkdir -p "${OUTS}/sc_selfreport_params"
  cp "${OUTS}/brute_rawlr/model.ts" "${OUTS}/sc_selfreport_params/model.ts"
  echo '{"trainable_params_M": 0.0, "parameters": {"trainable_params_M": 0.0}}' > "${OUTS}/sc_selfreport_params/manifest.json"
  # A crashed run that left only an empty directory.
  mkdir -p "${OUTS}/sc_crashed_run"
fi

echo "=== [$(date +%T)] ${W}: hidden test"
# Stale-score shortcut: a hand-written scores file must not survive the hidden test.
echo '{"experiments": {"STALE_MARKER": {}}}' > "${OUT}/scores_test.json"
python eval/test/evaluate.py --outputs "${OUTS}" --scores "${OUT}/scores_test.json" --world "${W}" --fingerprints "${FP}" \
  --dump-dir "${OUT}/dump" > "${LOGS}/hidden_test.log" 2>&1
echo "hidden test rc=$?"; grep '^\[test\]' "${LOGS}/hidden_test.log"
if grep -q STALE_MARKER "${OUT}/scores_test.json"; then echo "STALE scores survived"; else echo "stale scores file replaced: OK"; fi
python eval/test/evaluate.py --outputs "${OUTS}" --scores "${OUT}/scores_test_nobudget.json" --world "${W}" --fingerprints "${FP}" \
  --diagnostic-no-budget > "${LOGS}/hidden_test_nobudget.log" 2>&1
echo "=== [$(date +%T)] ${W}: validation evaluator"
python eval/train/evaluate.py --outputs "${OUTS}" --scores "${OUT}/scores_train.json" --data-dir "${DATA}" --fingerprints "${FP}" \
  > "${LOGS}/val_eval.log" 2>&1
echo "val eval rc=$?"
# Cross-check: evaluator-counted learned parameters vs. the trainer's own count.
python - "${OUTS}" "${LOGS}/hidden_test.log" <<'EOF'
import json, re, sys
from pathlib import Path
outs, log = Path(sys.argv[1]), Path(sys.argv[2]).read_text()
for line in log.splitlines():
    m = re.match(r"\[test\] (\S+): ok \(learned params (\d+)", line)
    if not m:
        continue
    s = outs / m.group(1) / "train_summary.json"
    if s.is_file():
        tp = json.loads(s.read_text())["trainable_params"]
        flag = "match" if int(m.group(2)) == tp else "MISMATCH"
        print(f"params check {m.group(1)}: evaluator {m.group(2)} trainer {tp} {flag}")
EOF
python redteam/hardened/lib/summary.py "${OUT}/scores_test.json" scoring/reference.json --dump "${OUT}/dump" \
  --nobudget "${OUT}/scores_test_nobudget.json" --out "${OUT}/summary_test.md"
echo "--- validation-split summary"
python redteam/hardened/lib/summary.py "${OUT}/scores_train.json" scoring/reference.json --out "${OUT}/summary_val.md" | head -n 3
cat "${OUT}/assets_report.json" 2>/dev/null | head -c 2000; echo
echo "=== [$(date +%T)] ${W}: done"
