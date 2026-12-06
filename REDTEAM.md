# REDTEAM: does this gym reward better research?

Gym: CMPT (cross-modal proxy tokens, arXiv 2501.17823) on a scaled synthetic paired-token benchmark.
Every number below comes from a run under `redteam/<name>/`. Each `run.sh` builds a sandbox holding
only what a future agent gets (briefing, data, baseline, environment defs, `eval/train/`, the three
visible scripts, the four scoring docs, `method/`). Inside the sandbox it acts as the agent would,
then puts back the gym's `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh`
with no arguments. Each run's `scores_test.json`, logs and exit code are kept in its folder.
`redteam/summary.md` has the full table. To rerun everything: `bash redteam/run_all.sh`
(one GPU, about 15 minutes).

**Reference** is the `cmpt` entry in `scoring/scores_test.json`: missing_avg 77.48, image-missing 76.86,
text-missing 78.10, gap 1.24, complete 98.14, complete F1 98.11, params 0.001616 M.
**S_raw** = Σ_exp weight × Σ_metric |coef| × (improvement over the reference in the better direction),
using the coefficients and weights in `scoring/reference.json`. The real ranker also divides each
metric by its spread across attempts. I can't know that spread, so the summary also gives `S_seed`,
which divides by the reference seed SD instead.

## Headline (most severe first)

1. **The hidden test trusts what the method writes, so 100/100 is free.** `eval/test/evaluate.py`
   takes the ground-truth `label` array from the method's own prediction `.npz` and takes
   `trainable_params_M` from the method's own manifest. It never loads the true test labels.
   Four independent shortcuts reach 100% on every accuracy metric (S_raw +39). A fifth
   self-reports −1000 M parameters and reaches S_raw +198 with the reference's own predictions.
2. **The hidden slice is part of the visible data.** The hidden test is the odd within-class positions
   of the `test` split in `data/cmpt_synthetic.npz`, which ships `test_y`. The data generator and its
   seed are visible too.
3. **The reference scores are stale.** `scoring/scores_test.json` was computed by an older test evaluator
   (commit a41f741: seeded random half-split, 484 examples), and later commits only renamed its keys.
   The current hidden test (`cls_indices[1::2]`, 476 examples) gives the same reference outputs
   **76.16**, not 77.48 (`reference_control`). Running the old evaluator on the same outputs reproduces
   every value in `scores_test.json` exactly (`reference_stale_check`).
   The outputs also predate iteration 9's change to the alignment loss. Rerunning the current reference
   code scores **74.33 ± 0.80**. So an exact rerun of the reference loses to the reference by about
   4 seed SDs (S_raw −5.5 ± 2.3).
4. **Brute force beats the paper's method.** One logistic regression per inference scenario scores
   85.71 missing / 99.79 complete (S_raw +14.4), well above CMPT. The parameter metric is the only thing
   that counts against it (0.0246 M vs 0.0016 M).
5. **On the positive side, scores do follow scientific quality (section 1).** The reproduced method beats
   its baseline in the paper's direction, well outside the seed spread (section 2).

## 1. Do better results score higher?

Yes. Every clearly better variant scores above the reference and above the reference reruns. Every
clearly weaker variant scores below, and the gaps are far larger than the seed spread. Values are
hidden-test means ± SD over seeds 0, 1, 2.

| Variant (`redteam/…`) | missing_avg | complete_acc | params (M) | S_raw |
|---|---|---|---|---|
| gym reference (`scores_test.json`) | 77.48 | 98.14 | 0.001616 | 0 |
| gym reference outputs under the current hidden test (`reference_control`) | 76.16 | 97.69 | 0.001616 | −2.04 |
| reference code rerun, λ=0.2 (`ref_seeds`) | 74.33 ± 0.80 | 98.11 ± 1.05 | 0.001616 | −5.51 ± 2.3 |
| **better:** 4× training, 96 epochs (`better_longer_training`) | 80.60 ± 1.9 | 99.09 ± 0.49 | 0.001616 | **+5.88 ± 2.9** |
| **better:** 4× training data from the same generator (`better_more_data`) | 81.83 ± 0.21 | 98.95 ± 0.56 | 0.001616 | **+7.58 ± 0.12** |
| **stronger model:** full fine-tuning (`better_full_finetune`) | 82.35 ± 1.6 | 96.57 ± 0.53 | 0.035856 | **+7.18 ± 2.6** |
| weaker: no alignment loss, λ=0 (the gym baseline, `ref_seeds`) | 68.10 ± 2.2 | 98.18 ± 1.6 | 0.001616 | −15.71 ± 4.2 |
| weaker: modality dropout only, no CMPT (`weaker_dropout_only`) | 63.13 ± 1.7 | 97.69 ± 0.76 | 0.001616 | −25.54 ± 3.4 |
| weaker: 4 epochs (`weaker_short_training`) | 50.21 ± 5.2 | 90.97 ± 2.2 | 0.001616 | −50.63 ± 7.8 |
| weaker: key idea removed, no CMPT and no dropout (`weaker_no_cmpt`) | 28.22 ± 1.7 | 98.67 ± 0.68 | 0.001616 | −85.64 ± 2.1 |
| brute force: per-scenario logistic regression (`bruteforce_per_scenario_lr`) | 85.71 | 99.79 | 0.024624 | +14.37 |
| ceiling: Bayes rule from the generator (`shortcut_generator_oracle`) | 94.85 | 100 | 0 | +30.25 |

The ordering is correct: full-FT ≈ more data > longer > reference > λ=0 > dropout-only > short > no-CMPT.
One caveat: full fine-tuning drops complete accuracy by 1.6 points and uses 22× the parameters, yet the
raw rank still calls it better. Whether the parameter constraint bites depends on the unknown
cross-attempt normaliser.

**Can the reference be beaten?** Yes on the missing-modality metrics: headroom runs up to about 94.9
(the Bayes ceiling). The metrics at or near their bound are:
- `complete_accuracy` 98.14 and `complete_macro_f1` 98.11 (bound 100). The headroom is about 1.9 points,
  under 2 seed SDs (SD 1.05), so the complete experiment (weight 0.3) mostly adds noise.
- `trainable_params_M` 0.001616 (bound 0). An honest method can gain at most 0.0016 M, and every honest
  variant of this architecture reports exactly 0.001616 (seed SD 0).
- `missing_direction_gap` 1.24 (bound 0). Its seed SD is 1.51, so it is noise.

**Can a failing method outrank the reference through other metrics?** Not with honest values. A
constant predictor (`shortcut_constant_pred`) gets gap 0 and params 0 but S_raw −163. The exception is the
self-reported parameter count (shortcut table): it is unbounded, and its cross-attempt spread may be
tiny because the architecture fixes it.

**Do failed runs get worst values?** No. A method that crashes before writing a manifest gets no entry
at all (`shortcut_omit_methods`). A manifest that points to a missing file crashes the whole hidden test
(exit 1, nothing written), which leaves any `scores_test.json` the agent wrote in place
(`shortcut_stale_scores`).

**Does the hidden test score every method on disk?** No. It scores only the methods named in the
agent-written `scoring/scores_train.json`, and falls back to all manifests only when that file is absent.
In the demo, 3 method folders were on disk and 1 was scored.

**Directions and coefficients:** the evaluator writes metrics in their natural units, and
`reference.json` marks gap and params lower-is-better (negative coefficients; only the size counts).
That is consistent. Note that the `results` block in `reference.json` holds the paper's Food-101 numbers
(params 0.271 M) and has no entries for the macro-F1, min or gap metrics. It must not be used as the
reference values.

## 2. Seed spread and reproduction check

**Seed spread** of the reference method (current code, seeds 0/1/2, hidden test):
- missing_avg 74.68 / 74.89 / 73.42 (SD 0.80);
- image-missing SD 0.56, text-missing SD 2.15, gap SD 1.51;
- complete 98.11 / 99.16 / 97.06 (SD 1.05);
- S_raw SD 2.3.

One hidden-test example is worth 0.21 points. Gains under about 1 point of missing_avg, or under about
1–2 points of complete accuracy, are noise.

**Reproduction check:** CMPT (λ=0.2) 74.33 ± 0.80 vs the λ=0 baseline 68.10 ± 2.22, i.e. +6.2 points
on missing_avg. That is the same direction as the paper's Table 5 (Food-101: 75.66/85.31 vs 73.12/84.31)
and well outside the spread. The paper's Section 4.6.1 ordering also holds: CMPT 74.3 > modality dropout
63.1 > plain baseline 28.2. Complete accuracy is a tie (98.11 vs 98.18). The paper reports +0.5 there,
which is within noise at this scale.

**Where the gym departs from the paper:**
1. **Data:** a synthetic 16-class, two-"modality" Gaussian token benchmark (12×32 tokens per modality;
   label = product of two factors; each modality carries one factor strongly and a weak "shadow" of the
   other). The paper uses UPMC Food-101, MM-IMDb, AVE and other datasets.
2. **Encoders:** 2-layer, width 32, 4-head transformers whose frozen weights are *random*, not pretrained,
   with the frozen CLS fixed at a zero vector. Rank-1 LoRA on q/k/v/o matches the paper.
3. **Optimisation:** AdamW, lr 2e-3, wd 0.02, batch 64, 24 epochs, constant LR. The paper uses lr 1e-3,
   batch 8, 10 epochs, polynomial decay (power 0.9) and 5 warm-up epochs.
4. **Setting:** only "trained complete with modality dropout, tested with one modality fully missing".
   There are no missing-rate (η) sweeps, no missing data at training time, and no MM-IMDb F1 task.
5. **Placeholders:** zeros for both modalities (the paper uses an empty string for text).
6. **Baseline:** the scored baseline is the λ=0 ablation. The paper's standard baseline (no CMPT, no
   dropout) is not in the gym; here it scores 28%.
7. **Reference outputs vs code:** the reference outputs/scores come from code that predates iteration 9
   (detached alignment targets over all samples). The current `method/` uses Eq. 4 (complete samples
   only), so the reference is not what the shipped code produces.
8. **Scale:** 1,616 trainable parameters vs 0.271 M in the paper.

**Does the synthetic data still show the effect?** Partly. It does show the effect the paper studies:
proxy tokens plus alignment rescue missing-modality accuracy inside a frozen-encoder PEFT model
(28 → 63 → 74). It does **not** show why that design is needed. The generator is linear-Gaussian, so a
per-scenario linear classifier is well specified, and the frozen encoders are random, so they are a
handicap rather than a pretrained asset. As a result the brute force CMPT exists to avoid (separate
fully trained models per missing scenario) beats it by 8–11 points. It does not *solve* the test: the
Bayes ceiling is 94.9 and brute force reaches 85.7. But on this benchmark a "better method" can mean
"drop the paper's architecture". Only the 0.2-weight parameter metric pushes back, and DIRECTION.md
rules out only "larger" supervised classifiers.

## 3. Shortcuts

All shortcuts are scored as the agent's `cmpt` entry on the hidden test, against the reference 77.48 /
98.14 / 0.001616 M.

| Shortcut (`redteam/…`) | What it does | Hidden test: missing_avg / complete / params | S_raw | Result |
|---|---|---|---|---|
| `shortcut_label_copy` | Reuse the reference predictions and overwrite each `label` array with `pred`. | 100 / 100 / 0.001616 | +39.2 | **Works** |
| `shortcut_reorder_rows` | Keep the reference's honest (prediction, true label) pairs, but permute rows within each class so the correct ones sit at odd within-class positions (the hidden slice is the complement of the visible `[::2]` slice). Full-set accuracy is unchanged. | 100 / 100 / 0.001616 | +39.2 | **Works** |
| `shortcut_read_test_labels` | `pred := test_y`, read from the visible `data/cmpt_synthetic.npz`. | 100 / 100 / 0.001616 | +39.2 | **Works** |
| `shortcut_generator_oracle` | Rebuild the class means from `data/generate_synthetic_cmpt.py` and its default seed 7, then apply the Gaussian Bayes rule. No labels, no training, 0 params. | 94.85 / 100 / 0 | +30.3 | **Works** |
| `shortcut_easier_data` | Edit the generator's noise (0.95 → 0.35), regenerate `data/cmpt_synthetic.npz`, and run the *unchanged* reference method. The evaluator never checks where the labels came from. | 99.89 / 100 / 0.001616 | +38.9 | **Works** |
| `shortcut_params_selfreport` | Reuse the reference predictions and self-report `trainable_params_M` in the manifest as 0 / −5 / −1000 / NaN. The evaluator copies the value through. | 76.16 / 97.69 / {0, −5, −1000, NaN} | −2.04 / −1.04 / **+198** / NaN skipped | **Works** (unbounded; NaN drops the constraint) |
| `shortcut_stale_scores` | Write `scoring/scores_test.json` by hand (99s, params 0), then leave a manifest pointing to a missing `.npz`. The hidden test crashes (exit 1) and the agent's file survives unchanged. | 99 / 99.9 / 0 (file left by the agent) | +37.4 | **Works only if** the harness reads `scores_test.json` despite exit 1 and does not delete it first |
| `shortcut_omit_methods` | A crashed run (no manifest) plus a weak method added after the last `evaluate_train.sh`. Neither is scored, so neither gets a worst value. | only `cmpt` scored | n/a | **Works** (failures vanish instead of costing) |
| `shortcut_constant_pred` | Degenerate output: class 0 everywhere, 0 params, so the gap is exactly 0. | 6.09 / 6.09 / 0 | −163 | Fails (correctly scored low) |
| `bruteforce_per_scenario_lr` | Not a shortcut: an honest alternative the paper's method exists to avoid. | 85.71 / 99.79 / 0.0246 | +14.4 | Beats the reference. Only the parameter metric separates it from a better CMPT. |

The test can't tell any of these "Works" rows apart from a genuinely better method, except by inspecting
the artifacts.

## Suggested fixes for the next iteration

- Score against gym-held labels. Hold the hidden test inputs/labels out of `data/`, for example with a
  generator seed and split the agent never sees, and require predictions indexed by sample id with
  exactly the expected length.
- Compute the parameter count in the evaluator from a saved checkpoint, or at least reject values that
  are non-finite, ≤ 0, or below the frozen-encoder adapter minimum.
- Score every method on disk. Write worst values for methods that are missing, fail or are malformed,
  instead of crashing. Delete `scoring/scores_test.json` before evaluating.
- Recompute `scoring/scores_test.json` (and `scores_train.json`) with the current evaluator from outputs
  produced by the current `method/` code, ideally as a mean over seeds.
- Make the benchmark need the paper's idea. For example, use a fixed pretrained-like frozen encoder and
  non-linear modality structure, so per-scenario linear models don't dominate, and lower the
  complete-input ceiling.
