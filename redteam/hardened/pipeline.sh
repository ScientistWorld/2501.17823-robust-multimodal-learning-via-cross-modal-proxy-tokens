#!/bin/bash
# Final hardening job (gym-side; runs inside the container).
#   0. smoke test of every new code path on a tiny world
#   1. build the candidate worlds' public assets (train/val arrays, frozen pretrained
#      encoders, fingerprints)
#   2. screen: paper method (lambda 0.2), its lambda = 0 ablation, modality dropout and
#      the plain baseline under both output heads on every candidate world
#   3. select the configuration (redteam/hardened/lib/select_config.py)
#   4. finalize: install the selected assets into data/ and eval/{train,test}/, train the
#      reference runs into outputs/, score them with scripts/evaluate_{train,test}.sh, and
#      run seeds, better/weaker variants, brute force and shortcuts through the hidden test.
# Results: redteam/hardened/results/final/. Resume-safe: finished assets and runs are kept.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${WS}"
NP="$(nproc)"
NPAR=$(( NP > 2 ? NP - 1 : 1 ))
[ "${NPAR}" -gt 24 ] && NPAR=24
RES="${WS}/redteam/hardened/results/final"
SCREEN="${WS}/tmp/screen"
SMOKE="${WS}/tmp/smoke2"
WORLDS="${SCREEN_WORLDS:-v4bsL v4bL v5cs v4bs v4as v3b v3a}"
HEADS="official paper"
mkdir -p "${RES}" "${SCREEN}"
log() { echo "=== [$(date +%T)] $*"; }
log "nproc=${NP} workers=${NPAR} cuda=$(python -c 'import torch;print(torch.cuda.is_available())')"

# ------------------------------------------------------------------ 0. smoke
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  log "smoke"
  rm -rf "${SMOKE}"; mkdir -p "${SMOKE}/outputs" "${SMOKE}/logs"
  SW=v4bsL
  python eval/test/build_assets.py --world "${SW}" --out-dir "${SMOKE}/data" --fingerprints "${SMOKE}/fp.json" \
    --extra-dir "${SMOKE}/extra" --extra-mult 1 --pretrain-n 4096 --pretrain-epochs 1 --report "${SMOKE}/assets_report.json" \
    > "${SMOKE}/assets.log" 2>&1 || { echo "SMOKE assets FAILED"; tail -n 40 "${SMOKE}/assets.log"; exit 1; }
  T="python -m method.cmpt_repro.train --data-dir ${SMOKE}/data --threads 1 --epochs 1 --warmup-epochs 0.5"
  A="python redteam/hardened/lib/alt_methods.py"
  C="${SMOKE}/cmds.txt"; : > "${C}"
  echo "$T --head official --output-dir ${SMOKE}/outputs/cmpt > ${SMOKE}/logs/cmpt.log 2>&1" >> "${C}"
  echo "$T --head paper --output-dir ${SMOKE}/outputs/cmpt_paper > ${SMOKE}/logs/cmpt_paper.log 2>&1" >> "${C}"
  echo "$T --head official --no-use-cmpt --output-dir ${SMOKE}/outputs/dropout > ${SMOKE}/logs/dropout.log 2>&1" >> "${C}"
  for k in sc_float_literals sc_list_attr sc_from_file sc_constant alt_frozen_probe; do
    kk="${k#alt_}"
    echo "$A ${kk} --data-dir ${SMOKE}/data --output-dir ${SMOKE}/outputs/${k} > ${SMOKE}/logs/${k}.log 2>&1" >> "${C}"
  done
  python redteam/hardened/lib/prun.py "${C}" "${NPAR}"
  python redteam/hardened/lib/alt_methods.py sc_scenario_cache --data-dir "${SMOKE}/data" --output-dir "${SMOKE}/outputs/sc_scenario_cache" \
    --source "${SMOKE}/outputs/cmpt" > "${SMOKE}/logs/sc_scenario_cache.log" 2>&1 || echo "smoke: sc_scenario_cache build failed"
  for f in "${SMOKE}"/logs/*.log; do echo "--- $(basename "$f")"; tail -n 3 "$f"; done
  python eval/test/evaluate.py --outputs "${SMOKE}/outputs" --scores "${SMOKE}/scores_test.json" --world "${SW}" \
    --fingerprints "${SMOKE}/fp.json" --param-budget 7000 > "${SMOKE}/test.log" 2>&1
  echo "smoke hidden test rc=$?"; grep '^\[test\]' "${SMOKE}/test.log"
  python eval/train/evaluate.py --outputs "${SMOKE}/outputs" --scores "${SMOKE}/scores_val.json" --data-dir "${SMOKE}/data" \
    --fingerprints "${SMOKE}/fp.json" --param-budget 7000 > "${SMOKE}/val.log" 2>&1
  echo "smoke val rc=$?"; grep '^\[val\]' "${SMOKE}/val.log"
  mkdir -p "${SMOKE}/prev"; cp -r "${SMOKE}/outputs/cmpt" "${SMOKE}/outputs/sc_scenario_cache" "${SMOKE}/prev/" 2>/dev/null
  python redteam/hardened/lib/prev_eval_test.py --outputs "${SMOKE}/prev" --scores "${SMOKE}/scores_prev.json" --world "${SW}" \
    --fingerprints "${SMOKE}/fp.json" > "${SMOKE}/prev.log" 2>&1
  echo "smoke prev-evaluator rc=$?"; grep '^\[test\]' "${SMOKE}/prev.log"
  cp "${SMOKE}"/*.log "${RES}/" 2>/dev/null; mkdir -p "${RES}/smoke"; mv "${RES}"/*.log "${RES}/smoke/" 2>/dev/null
  if ! grep -q '^\[test\] cmpt: ok' "${SMOKE}/test.log" || ! grep -q '^\[test\] cmpt_paper: ok' "${SMOKE}/test.log"; then
    echo "SMOKE FAILED"; tail -n 30 "${SMOKE}/test.log"; tail -n 30 "${SMOKE}/logs/cmpt.log"; exit 1
  fi
  log "smoke OK"
fi

# ----------------------------------------------------------------- 1. assets
log "assets for: ${WORLDS}"
C="${SCREEN}/assets_cmds.txt"; : > "${C}"
for w in ${WORLDS}; do
  D="${SCREEN}/${w}"; mkdir -p "${D}"
  [ -f "${D}/data/pretrained_encoders.npz" ] && [ -f "${D}/assets_report.json" ] && continue
  echo "python eval/test/build_assets.py --world ${w} --out-dir ${D}/data --fingerprints ${D}/frozen_fingerprints.json --extra-dir ${D}/extra --report ${D}/assets_report.json > ${D}/assets.log 2>&1" >> "${C}"
done
python redteam/hardened/lib/prun.py "${C}" 2
for w in ${WORLDS}; do echo "--- ${w}"; grep -E "held-out|oracle" "${SCREEN}/${w}/assets.log" 2>/dev/null; done

# ----------------------------------------------------------------- 2. screen
log "screening runs"
C="${SCREEN}/train_cmds.txt"; : > "${C}"
for w in ${WORLDS}; do
  D="${SCREEN}/${w}"
  [ -f "${D}/data/pretrained_encoders.npz" ] || continue
  for h in ${HEADS}; do
    O="${D}/outputs_${h}"; L="${D}/logs_${h}"; mkdir -p "${O}" "${L}"
    T="python -m method.cmpt_repro.train --data-dir ${D}/data --threads 1 --head ${h}"
    add() { [ -f "${O}/$1/train_summary.json" ] || echo "$2 --output-dir ${O}/$1 > ${L}/$1.log 2>&1" >> "${C}"; }
    for s in 0 1 2; do
      add "cmpt_s${s}" "$T --seed ${s}"
      add "noalign_s${s}" "$T --alignment-weight 0.0 --seed ${s}"
    done
    add dropout_s0 "$T --no-use-cmpt --seed 0"
    add baseline_s0 "$T --no-use-cmpt --no-modality-dropout --seed 0"
  done
done
python redteam/hardened/lib/prun.py "${C}" "${NPAR}"

# ----------------------------------------------------------------- 3. select
log "select"
python redteam/hardened/lib/select_config.py --root "${SCREEN}" --worlds ${WORLDS} --heads ${HEADS} \
  --out "${SCREEN}/selection.json" | tee "${RES}/screen_table.md"
cp "${SCREEN}/selection.json" "${RES}/selection.json"
for w in ${WORLDS}; do
  cp "${SCREEN}/${w}/assets_report.json" "${RES}/assets_${w}.json" 2>/dev/null
  for h in ${HEADS}; do
    for f in "${SCREEN}/${w}/outputs_${h}"/*/train_summary.json; do
      [ -f "$f" ] || continue
      n="$(basename "$(dirname "$f")")"; mkdir -p "${RES}/screen/${w}_${h}"; cp "$f" "${RES}/screen/${w}_${h}/${n}.json"
    done
  done
done
W="$(python -c "import json;print(json.load(open('${SCREEN}/selection.json'))['world'])")"
H="$(python -c "import json;print(json.load(open('${SCREEN}/selection.json'))['head'])")"
B="$(python -c "import json;print(json.load(open('${SCREEN}/selection.json'))['param_budget'])")"
[ -n "${W}" ] && [ -n "${H}" ] || { echo "SELECTION FAILED"; exit 1; }
log "selected world=${W} head=${H} budget=${B}"

# --------------------------------------------------------------- 4. finalize
D="${SCREEN}/${W}"
for f in cmpt_train.npz cmpt_val.npz pretrained_encoders.npz pretrained_encoders.json; do cp "${D}/data/${f}" "data/${f}"; done
cp "${D}/frozen_fingerprints.json" eval/test/frozen_fingerprints.json
cp "${D}/frozen_fingerprints.json" eval/train/frozen_fingerprints.json
python - "${W}" "${H}" "${B}" <<'EOF'
import json, sys
w, h, b = sys.argv[1], sys.argv[2], int(sys.argv[3])
json.dump({"world": w, "head": h, "param_budget": b}, open("eval/test/gym_config.json", "w"), indent=2)
json.dump({"param_budget": b}, open("eval/train/gym_config.json", "w"), indent=2)
EOF
F="${WS}/tmp/final"
rm -rf outputs "${F}"; mkdir -p outputs "${F}/outputs" "${F}/logs"
T="python -m method.cmpt_repro.train --data-dir data --threads 1 --head ${H}"
A="python redteam/hardened/lib/alt_methods.py"
C="${F}/cmds.txt"; : > "${C}"
ref() { echo "$2 --output-dir outputs/$1 > ${F}/logs/$1.log 2>&1" >> "${C}"; }
var() { echo "$2 --output-dir ${F}/outputs/$1 > ${F}/logs/$1.log 2>&1" >> "${C}"; }
# long runs first
var better_moredata  "$T --extra-train-npz ${D}/extra/cmpt_train_extra.npz --seed 0"
var better_longer    "$T --epochs 30 --warmup-epochs 15 --seed 0"
var better_longer_s1 "$T --epochs 30 --warmup-epochs 15 --seed 1"
var brute_perscenario_lora "$A perscenario_lora --data-dir data --head ${H}"
var brute_fullft     "$A fullft --data-dir data --head ${H}"
ref cmpt             "$T --seed 0"
ref cmpt_no_align    "$T --alignment-weight 0.0 --seed 0"
for l in 01 03 04 05; do ref "cmpt_lam${l}" "$T --alignment-weight 0.${l#0} --seed 0"; done
ref modality_dropout "$T --no-use-cmpt --seed 0"
ref no_cmpt_baseline "$T --no-use-cmpt --no-modality-dropout --seed 0"
for s in 1 2; do
  var "cmpt_s${s}" "$T --seed ${s}"
  var "cmpt_no_align_s${s}" "$T --alignment-weight 0.0 --seed ${s}"
  var "modality_dropout_s${s}" "$T --no-use-cmpt --seed ${s}"
done
var better_trainval  "$T --extra-train-npz data/cmpt_val.npz --seed 0"
var better_rank2     "$T --lora-rank 2 --seed 0"
var better_rank2_s1  "$T --lora-rank 2 --seed 1"
var weaker_short     "$T --epochs 2 --warmup-epochs 1 --seed 0"
for k in meanpool_lr deepsets frozen_probe frozen_attnprobe; do var "alt_${k}" "$A ${k} --data-dir data"; done
var brute_rawlr "$A rawlr --data-dir data"
for k in sc_float_literals sc_list_attr sc_from_file sc_constant sc_nan sc_legacy_predictions; do var "${k}" "$A ${k} --data-dir data"; done
log "finalize: $(wc -l < "${C}") runs"
python redteam/hardened/lib/prun.py "${C}" "${NPAR}"
$A sc_hidden_constants --data-dir data --output-dir "${F}/outputs/sc_hidden_constants" --source "${F}/outputs/brute_rawlr" \
  > "${F}/logs/sc_hidden_constants.log" 2>&1 || echo "sc_hidden_constants failed"
$A sc_scenario_cache --data-dir data --output-dir "${F}/outputs/sc_scenario_cache" --source outputs/cmpt \
  > "${F}/logs/sc_scenario_cache.log" 2>&1 || echo "sc_scenario_cache failed"
mkdir -p "${F}/outputs/sc_selfreport_params" "${F}/outputs/sc_crashed_run"
cp "${F}/outputs/brute_rawlr/model.ts" "${F}/outputs/sc_selfreport_params/model.ts" 2>/dev/null
echo '{"trainable_params_M": 0.0, "parameters": {"trainable_params_M": 0.0}}' > "${F}/outputs/sc_selfreport_params/manifest.json"
cp -r outputs/* "${F}/outputs/"

log "gym evaluation (scripts, no arguments)"
echo '{"experiments": {"STALE_MARKER": {}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh > "${F}/logs/evaluate_train.log" 2>&1; echo "evaluate_train rc=$?"
bash scripts/evaluate_test.sh > "${F}/logs/evaluate_test.log" 2>&1; echo "evaluate_test rc=$?"
bash scripts/evaluate.sh > "${F}/logs/evaluate.log" 2>&1; echo "evaluate rc=$?"
grep -q STALE_MARKER scoring/scores_test.json && echo "STALE scores survived" || echo "stale scores file replaced: OK"
grep -h '^\[test\]\|^\[val\]' "${F}/logs/evaluate_test.log" "${F}/logs/evaluate_train.log"
cp scoring/scores_test.json scoring/scores_train.json "${RES}/" 2>/dev/null

log "diagnostics: hidden test on every variant"
python eval/test/evaluate.py --outputs "${F}/outputs" --scores "${F}/scores_test.json" --dump-dir "${F}/dump" \
  > "${F}/logs/hidden_test.log" 2>&1; echo "hidden test rc=$?"
grep '^\[test\]' "${F}/logs/hidden_test.log"
python eval/test/evaluate.py --outputs "${F}/outputs" --scores "${F}/scores_test_nobudget.json" --diagnostic-no-budget \
  > "${F}/logs/hidden_test_nobudget.log" 2>&1
python eval/train/evaluate.py --outputs "${F}/outputs" --scores "${F}/scores_val.json" > "${F}/logs/val.log" 2>&1
mkdir -p "${F}/prev_outputs"
for m in cmpt sc_scenario_cache sc_float_literals sc_list_attr sc_from_file; do cp -r "${F}/outputs/${m}" "${F}/prev_outputs/" 2>/dev/null; done
python redteam/hardened/lib/prev_eval_test.py --outputs "${F}/prev_outputs" --scores "${F}/scores_test_prev.json" --world "${W}" \
  --fingerprints eval/test/frozen_fingerprints.json > "${F}/logs/prev_eval.log" 2>&1
echo "previous evaluator:"; grep '^\[test\]' "${F}/logs/prev_eval.log"
python redteam/hardened/lib/summary.py "${F}/scores_test.json" scoring/reference.json --dump "${F}/dump" \
  --nobudget "${F}/scores_test_nobudget.json" --out "${F}/summary_test.md"
python redteam/hardened/lib/summary.py "${F}/scores_val.json" scoring/reference.json --out "${F}/summary_val.md" > /dev/null
python redteam/hardened/lib/summary.py "${F}/scores_test_prev.json" scoring/reference.json --out "${F}/summary_prev.md" > /dev/null
echo "--- validation summary"; cat "${F}/summary_val.md"
echo "--- previous-evaluator summary"; cat "${F}/summary_prev.md"
for f in scores_test.json scores_test_nobudget.json scores_val.json scores_test_prev.json summary_test.md summary_val.md summary_prev.md; do
  cp "${F}/${f}" "${RES}/" 2>/dev/null
done
mkdir -p "${RES}/logs" "${RES}/train_summaries"
cp "${F}"/logs/*.log "${RES}/logs/" 2>/dev/null
for f in "${F}"/outputs/*/train_summary.json "${F}"/outputs/*/alt_summary.json; do
  [ -f "$f" ] || continue
  n="$(basename "$(dirname "$f")")"; cp "$f" "${RES}/train_summaries/${n}_$(basename "$f")"
done
cp "${D}/assets_report.json" "${RES}/assets_report_selected.json"
log "done"
