#!/bin/bash
# Final-iteration check job (gym-side; runs inside the container, CPU only).
#   1. retrain the gym's reference runs from the final code, one at a time with
#      nothing else running (training is deterministic: fixed seeds, one thread)
#   2. score them through the gym scripts with no arguments (scores_{train,test}.json, scores.json)
#      and compare with the scores stored before this iteration
#   3. build the new parameter-hiding shortcut artifacts
#   4. hidden test (final evaluator) on every saved variant / brute force / shortcut of the
#      previous job plus the new shortcuts; validation evaluator on the same set
#   5. the pre-fix evaluator on the new shortcuts ("before")
# Results: redteam/hardened/results/final2/.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${WS}"
RES="${WS}/redteam/hardened/results/final2"
F="${WS}/tmp/final"            # saved outputs of the previous job (variants, brute force, shortcuts)
NP="$(nproc)"
NPAR=$(( NP > 2 ? NP - 1 : 1 ))
mkdir -p "${RES}/logs" "${F}/outputs"
log() { echo "=== [$(date +%T)] $*"; }
log "nproc=${NP}"

# ------------------------------------------------------------- 1. reference runs
cp scoring/scores_test.json "${RES}/scores_test_before.json"
cp scoring/scores_train.json "${RES}/scores_train_before.json"
rm -rf tmp/outputs_prev
[ -d outputs ] && mv outputs tmp/outputs_prev
mkdir -p outputs
T="python -m method.cmpt_repro.train --data-dir data --threads 1 --seed 0"
ref() {
  local name="$1"; shift
  log "train ${name} $*"
  ${T} --output-dir "outputs/${name}" "$@" > "${RES}/logs/train_${name}.log" 2>&1 || echo "TRAIN FAILED ${name}"
  tail -n 1 "${RES}/logs/train_${name}.log"
}
ref cmpt --alignment-weight 0.2
ref cmpt_no_align --alignment-weight 0.0
for l in 01 03 04 05; do ref "cmpt_lam${l}" --alignment-weight "0.${l#0}"; done
ref modality_dropout --no-use-cmpt
ref no_cmpt_baseline --no-use-cmpt --no-modality-dropout

# ------------------------------------------------------------- 2. gym scoring
log "gym scoring (scripts, no arguments)"
bash scripts/evaluate_train.sh > "${RES}/logs/evaluate_train.log" 2>&1; echo "evaluate_train rc=$?"
bash scripts/evaluate_test.sh > "${RES}/logs/evaluate_test.log" 2>&1; echo "evaluate_test rc=$?"
bash scripts/evaluate.sh > "${RES}/logs/evaluate.log" 2>&1; echo "evaluate rc=$?"
grep -h '^\[test\]\|^\[val\]' "${RES}/logs/evaluate_test.log" "${RES}/logs/evaluate_train.log"
cp scoring/scores_test.json scoring/scores_train.json scoring/scores.json "${RES}/"
python - "${RES}" <<'EOF'
import json, sys
res = sys.argv[1]
for split in ("test", "train"):
    a = json.load(open(f"{res}/scores_{split}_before.json"))["experiments"]
    b = json.load(open(f"{res}/scores_{split}.json"))["experiments"]
    worst = 0.0
    for e in b:
        for m, r in b[e]["results"].items():
            for k, v in r.items():
                old = a.get(e, {}).get("results", {}).get(m, {}).get(k)
                if old is None:
                    print(f"[{split}] {m}.{k}: no previous value")
                    continue
                worst = max(worst, abs(old - v))
                if abs(old - v) > 1e-9:
                    print(f"[{split}] {e[:22]} {m}.{k}: before {old:.4f} after {v:.4f}")
    print(f"[{split}] max |after - before| over all reference runs and metrics: {worst:.6f}")
EOF

# ------------------------------------------------------------- 3. new shortcuts
log "build new parameter-hiding shortcuts"
A="python redteam/hardened/lib/alt_methods.py"
C="${RES}/build_cmds.txt"; : > "${C}"
for k in sc_str_attr sc_str_literals sc_int_literals sc_bool_attr sc_smallint_attr; do
  rm -rf "${F}/outputs/${k}"
  echo "${A} ${k} --data-dir data --output-dir ${F}/outputs/${k} > ${RES}/logs/build_${k}.log 2>&1" >> "${C}"
done
python redteam/hardened/lib/prun.py "${C}" "${NPAR}"
for k in sc_str_attr sc_str_literals sc_int_literals sc_bool_attr sc_smallint_attr; do
  echo "--- ${k}"; tail -n 2 "${RES}/logs/build_${k}.log" | cut -c1-400
done

# ------------------------------------------------------------- 4. hidden test on everything
for d in outputs/*/; do
  m="$(basename "${d}")"; rm -rf "${F}/outputs/${m}"; cp -r "${d}" "${F}/outputs/${m}"
done
log "hidden test (final evaluator) on $(ls "${F}/outputs" | wc -l) methods"
rm -rf tmp/final2_dump
python eval/test/evaluate.py --outputs "${F}/outputs" --scores "${RES}/scores_test_all.json" --dump-dir tmp/final2_dump \
  > "${RES}/logs/hidden_test_all.log" 2>&1; echo "hidden test rc=$?"
grep '^\[test\]' "${RES}/logs/hidden_test_all.log"
log "validation evaluator on the same set"
python eval/train/evaluate.py --outputs "${F}/outputs" --scores "${RES}/scores_val_all.json" \
  > "${RES}/logs/val_all.log" 2>&1; echo "val rc=$?"
grep '^\[val\]' "${RES}/logs/val_all.log"

# ------------------------------------------------------------- 5. before the fix
log "pre-fix evaluator on the parameter-hiding shortcuts"
P="tmp/prev2_outputs"; rm -rf "${P}"; mkdir -p "${P}"
for m in cmpt sc_float_literals sc_list_attr sc_str_attr sc_str_literals sc_int_literals sc_bool_attr sc_smallint_attr; do
  [ -d "${F}/outputs/${m}" ] && cp -r "${F}/outputs/${m}" "${P}/"
done
python redteam/hardened/lib/prev2_eval_test.py --outputs "${P}" --scores "${RES}/scores_test_prev2.json" \
  > "${RES}/logs/prev2_eval.log" 2>&1; echo "pre-fix evaluator rc=$?"
grep '^\[test\]' "${RES}/logs/prev2_eval.log"

# ------------------------------------------------------------- summaries
python redteam/hardened/lib/summary.py "${RES}/scores_test_all.json" scoring/reference.json --dump tmp/final2_dump \
  --out "${RES}/summary_test.md"
echo "--- validation summary"
python redteam/hardened/lib/summary.py "${RES}/scores_val_all.json" scoring/reference.json --out "${RES}/summary_val.md"
echo "--- pre-fix evaluator summary"
python redteam/hardened/lib/summary.py "${RES}/scores_test_prev2.json" scoring/reference.json --out "${RES}/summary_prev2.md"
mkdir -p "${RES}/train_summaries"
for f in outputs/*/train_summary.json; do cp "$f" "${RES}/train_summaries/$(basename "$(dirname "$f")").json"; done
for k in sc_str_attr sc_str_literals sc_int_literals sc_bool_attr sc_smallint_attr; do
  [ -f "${F}/outputs/${k}/alt_summary.json" ] && cp "${F}/outputs/${k}/alt_summary.json" "${RES}/train_summaries/${k}_alt_summary.json"
done
log "done"
