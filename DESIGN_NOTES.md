> **Superseded.** These notes describe the pre-hardening evaluators (prediction files, a split of visible data). The current contract and evaluators are described in `briefing/evaluation.md` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checks

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both split evaluators enumerate method manifests from `outputs/` or accept explicit method names, without a hardcoded method default.
- Checked that split evaluators read saved prediction artifacts from method manifests and do not import from `method/`.
- Checked for train/test cross-imports under `eval/train/` and `eval/test/`; none were present.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split evaluation scripts.

## Changes

- Added missing-side metric triangulation to both split evaluators:
  - `missing_avg_macro_f1` catches class-distribution shortcuts that preserve accuracy.
  - `missing_min_accuracy` rewards methods that handle both missing-modality directions instead of optimizing only the easier one.
  - `missing_direction_gap` penalizes asymmetric missing-modality behavior, matching the paper's claim of balanced robustness.
- Added required `description` fields to all nonzero metric definitions in `scoring/reference.json`.
- Added the new missing-modality metric definitions to the existing missing-modality experiment in `scoring/reference.json`; no new experiments were created and the existing paper-result blocks were left unchanged.

## Runtime Concerns For Next Iteration

- The split scripts now compute the expanded train/test metric set, but legacy `scripts/evaluate.sh` still routes through `eval/evaluate_predictions.py`, which computes only the pre-split metric set. If the runner expects unsplit `scores.json` to include every metric in `reference.json`, update the legacy evaluator in a later iteration; it was outside this iteration's edit scope.
- The held-out slice is a deterministic stratified half of the saved test predictions. That is lightweight and method-agnostic, but it is still an IID split of one synthetic benchmark. Watch for saturation or very low variance if the next run produces near-perfect scores.
- The test evaluator defaults to scoring methods present in `scoring/scores_train.json` and falls back to manifest enumeration. That keeps train/test method coverage aligned, but a missing train score file will cause test to score every manifest under `outputs/`.
