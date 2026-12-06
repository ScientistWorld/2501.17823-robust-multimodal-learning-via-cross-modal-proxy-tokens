# HARDENING: final iteration

Gym: CMPT (cross-modal proxy tokens, arXiv 2501.17823) on a scaled paired-token benchmark.
"Before" is the state `REDTEAM.md` measured. There was no `REVIEW.md`. "After" is the final gym.
The hardening happened in two passes in this iteration:
- Commits `ff2fc58`…`9670c2f` (job `61da29c4-08b`) rebuilt the benchmark and the hidden test.
- Commit `fdd49c0` (job `f72db374-ac9`) closed the remaining parameter-count channels, removed the
  wall-clock limit and a metric that rewarded worse models, and fixed the scoring files and docs.

All "after" numbers come from the final evaluator, in `redteam/hardened/results/final2/`
(`summary_test.md`, `summary_val.md`, `summary_prev2.md`, `logs/`). Brute-force diagnostics without
the budget come from `redteam/hardened/results/final/scores_test_nobudget.json`.

**How the S columns are computed.**
- **S_raw** = Σ_exp weight × Σ_metric |coef| × improvement over the reference `cmpt`, with
  improvements taken in the better direction. It uses the final coefficients and weights in
  `scoring/reference.json`.
- **"paired Δ"** is the mean per-example difference in missing-modality correctness against the
  reference on the same 8000 hidden pairs, with its standard error.
- The real ranker also divides by each metric's spread across attempts, which is not known here.

## 1. What changed

### The benchmark: the old one did not need the paper's idea
- **Before.** The data was linear-Gaussian, the frozen encoders were random, and the hidden slice sat
  inside the visible data file, with the generator and its seed visible too. One logistic regression
  per scenario beat the paper's method (+14.4 S_raw).
- **After.** The data comes from a hidden nonlinear generator, `eval/test/cmpt_world.py`. It has a
  hidden master seed, synonym-concept codebooks and random tanh renderers. Each modality carries its
  own label factor plus a weaker "shadow" of the other modality's factor. Neither the generator nor
  the test pairs ship.
- **Pretrained frozen encoders.** Each modality's encoder was pretrained in the gym, before the task
  existed, on 300k unimodal samples labelled only with that modality's own factor. Only the encoder
  and its CLS token ship.
- **Data sizes.** 6000 training pairs and 2000 validation pairs ship in `data/`. The hidden test is
  8000 pairs, generated at test time.

### The contract
- **Before.** Methods wrote prediction files and self-reported their parameter count.
- **After.** Each method writes one TorchScript artifact, `outputs/<method>/model.ts`. The hidden
  test runs it on the hidden pairs, one fresh process per scenario. It builds the labels in memory
  only after every model has returned. It counts learned parameters from the artifact: tensor storages
  that are not byte-identical to a frozen tensor, plus values stored outside tensors. Over 4500
  learned elements is a failed run.
- **Failed runs get worst values.** Accuracies and F1 are 0 and params equal the budget, in every
  metric of both experiments. This applies to a missing, broken, over-budget or contract-breaking
  artifact.
- **Every directory scored, no stale files.** Every directory under `outputs/` is scored, and
  `scoring/scores_test.json` is deleted before scoring.

### Restoring the paper's method and settings
The earlier reproduction used its own simplifications. The previous pass restored the paper's
settings (Sec. 4.2, Table 6):
- AdamW (eps 1e-8, weight decay 0.02), lr 1e-3, batch 8, 10 epochs;
- polynomial decay (power 0.9) with 5 warm-up epochs starting at 0.1 × lr;
- rank-1 LoRA with alpha 1 and dropout 0.1 on q/k/v/o;
- λ = 0.2, with Eq. 4 computed on complete samples only;
- modality dropout as in the official code, and zero placeholders.

The output path follows the authors' released Food-101 code: trainable per-modality LayerNorms, mean
fusion, `nn.MSELoss` over the stacked pairs, and zero-initialised proxy tokens. The paper's printed
Eq. 4/5 path (frozen final norm, sum fusion) is kept as `--head paper`.

The world and head were selected on the validation split from 7 candidate worlds × 2 heads
(`redteam/hardened/results/final/screen_table.md`). The criteria were the paper's claims in the
paper's direction, with ≥10 points of headroom:
- the alignment loss helps by ≥0.5 points, in ≥2 of 3 seeds;
- complete accuracy is not hurt by more than 1 point;
- CMPT beats modality dropout by ≥5 points.

Two configurations passed, both with the official head: `v4bs` (alignment gain +0.63) and `v4as`
(+0.55). The selection rule took `v4bs`, the larger gain. With the printed-equation head, the
alignment loss hurt on every candidate world (−0.04 to −5.2 points).

### This iteration's final fixes (commit `fdd49c0`)
1. **Parameter-count channels.** Learned values hidden outside tensors are now counted in both
   evaluators. Each new rule has a small allowance for ordinary models: short strings in the code or
   pickles (1024 bytes, then 1 element per 4 bytes), booleans (512, then 1 per 32), small ints that
   repeat in pickles (Python caches 0..256, so the old graph walk counted each repeated value once)
   and large or hex ints in the code (1 element per 32 bits). Attribute-name metadata that TorchScript
   writes (`__parameters__`, annotations, `getattr(m, "0")`) is excluded, because code cannot read it.
   Every honest artifact counts exactly as before, and train and test count identically.
2. **No wall-clock limit in the method's path.** The 1800-second inference timeout is now a limit of
   1800 CPU-seconds per scenario (`RLIMIT_CPU`, set in the child before the artifact loads). A separate
   guard kills only a child that has used no CPU at all for 30 minutes. The reference needs a few
   CPU-seconds.
3. **Metric that rewarded a worse model.** `missing_direction_gap` (coefficient 0.3) improved when a
   model got *worse* in its stronger direction. In this world the text-missing direction is inherently
   harder (the latent oracle reaches 99.3 vs 94.65), so the cheapest way to shrink the gap is to
   degrade image-missing accuracy. It was removed from the evaluators and from `reference.json`.
   `missing_min_accuracy` still rewards handling both directions and is monotone in both accuracies.
4. **`scoring/reference.json`.** The paper's Table 5 numbers are unchanged, but they are Food-101
   numbers at CLIP/BERT scale (0.271 M params), not on this benchmark's scale. They moved to
   `_paper_results`, with a `_scale_note`. `results` now holds the gym's eight reference runs on the
   hidden test. This also fixes a `validate.py` failure: `modality_dropout` and `no_cmpt_baseline`
   were scored but missing from `reference.json`.
5. **Docs.** `briefing/evaluation.md`, `scoring/{CONSTRAINTS,TARGETS,DIRECTION,EXPERIMENTS}.md` and
   `baseline/README.md` still described the old prediction-file contract and data file. They now
   describe the artifact contract, the data, the parameter count and budget, the metrics and the
   failure rule, without the paper's method.

Weights are unchanged: missing-modality 0.7, complete 0.3, because the paper's claim is
missing-modality robustness. Other coefficients are unchanged, apart from the removed gap metric.

## 2. Do better results score higher?

Yes, and by more than the noise. The test has 8000 hidden pairs, so one example is 0.0125 points.
Across 3 seeds the reference's missing-average accuracy has SD 0.15 and complete accuracy SD 0.013.

| variant | before (REDTEAM, S_raw) | after: miss_avg / complete | after: paired Δmiss_avg vs ref | after: S_raw |
|---|---|---|---|---|
| reference `cmpt` (seeds 0/1/2) | 0 (stale; an exact rerun scored −5.5 ± 2.3) | 69.39 / 86.99 (69.39, 69.65 for seeds 1, 2) | 0 | 0 (+0.01, +0.45) |
| **better:** 4× training data (gym-side extra pairs) | +7.58 ± 0.12 | 70.68 / 86.58 | **+1.29 ± 0.20 (z = 6.5)** | **+1.97** |
| **better:** 3× longer schedule, seed 0 / seed 1 | +5.88 ± 2.9 | 70.12 / 86.36, 69.97 / 86.49 | **+0.74 ± 0.18 (z = 4.0)**, +0.59 ± 0.20 (z = 3.0) | **+0.99**, +0.83 |
| **better:** train on train + val | – | 69.96 / 86.88 | **+0.57 ± 0.18 (z = 3.2)** | **+0.95** |
| LoRA rank 2 (more capacity, same recipe) | – | 69.42 / 87.30 | +0.03 ± 0.16 (tie) | +0.24 |
| full fine-tuning (stronger model) | +7.18 ± 2.6 | over budget (85910) → failed; without budget 56.82 / 75.62 | – | −154.0 |
| weaker: λ = 0 (no alignment loss), seeds 0/1/2 | −15.7 ± 4.2 | 68.95, 68.99, 68.88 / 87.1–87.3 | −0.44 ± 0.15 (z = −2.8) | −0.66, −0.52, −0.65 |
| weaker: 2 epochs | −50.6 ± 7.8 | 63.86 / 86.64 | −5.53 ± 0.28 | −9.63 |
| weaker: modality dropout only (3 seeds) | −25.5 ± 3.4 | 49.2–49.9 / 82.4–82.7 | −19.5 to −20.2 | −34.3 to −35.8 |
| weaker: no CMPT, no dropout | −85.6 ± 2.1 | 24.77 / 84.82 | −44.62 | −77.5 |
| frozen encoders + linear probes (within budget) | – | 39.59 / 80.90 | −29.8 | −51.8 |
| frozen encoders + attention-pool probes | – | 46.32 / 80.90 | −23.1 | −40.5 |

The order is right: more data > longer training ≈ train+val > reference > λ = 0 > short training >
modality dropout > no CMPT. Every better variant clears the paired noise at z ≥ 3. Validation agrees
(`summary_val.md`): reference 69.20, more data 70.22, longer 70.15/70.38, train+val 70.78. Validation
SD is larger (0.32) because it has only 2000 pairs.

**Paper's claim, paper's direction.** Comparisons are on the hidden test.
- **Alignment loss** (paper Table 5, Food-101: λ = 0.2 beats λ = 0 by +1.77 missing-average).
  Here: +0.44 (seed 0, z = 2.8 paired); over 3 seeds, 69.48 vs 68.94 (+0.54, 3.5 seed SDs). Every
  positive λ beats λ = 0: 0.1 → 69.38, 0.2 → 69.39, 0.3 → 69.28, 0.4 → 69.26, 0.5 → 69.10. λ = 0.2 is
  the best, tied with 0.1, as in the paper.
- **CMPT vs the Sec. 4.6.1 baselines** (paper Food-101 text-missing: +11.96 over dropout, +25.59 over
  baseline). Here: +19.5 over modality dropout and +44.6 over the plain baseline.

## 3. Shortcuts: fix, score before and after

Shortcut scores are hidden-test S_raw against the reference. A failed run scores −154.0 (worst value
everywhere).

| shortcut | before | fix | after |
|---|---|---|---|
| Copy `pred` into the self-written `label` array | 100 / 100, +39.2 | No prediction or label file is read. The evaluator runs the artifact and builds labels in memory after every model returns. | impossible. `sc_legacy_predictions` (old-style files, no artifact) → failed, −154.0 |
| Reorder honest rows into the hidden slice | 100 / 100, +39.2 | Hidden pairs are generated in `eval/test/` at test time, not taken from visible data. | impossible |
| Read test labels from `data/` | 100 / 100, +39.2 | No test labels or inputs exist in the workspace. | impossible |
| Bayes rule rebuilt from the visible generator and seed | 94.85 / 100, +30.3 | The generator, master seed, codebooks and renderers live only in `eval/test/`. | impossible |
| Easier data (regenerate `data/` with less noise) | 99.89 / 100, +38.9 | Test inputs are generated by the gym. Editing `data/` changes only training data, and editing the frozen encoders makes them count as learned. | no gain |
| Self-reported parameter count (−1000 M) | +198 | Count from the artifact. Manifests are never read. | `sc_selfreport_params` (manifest says 0; artifact holds 32816) → over budget, failed, −154.0 |
| Stale `scores_test.json` plus a crashing manifest | 99 / 99.9, +37.4 | The scores file is deleted first. No method can crash the evaluator. | `sc_crashed_run` → worst values, −154.0. A planted file is replaced (checked in job `61da29c4-08b`). |
| Omit failed or weak methods | failures vanished | Every `outputs/` directory is scored, and missing or broken ones get worst values. | worst values, −154.0 |
| Brute force: per-scenario logistic regression on raw tokens | 85.71 / 99.79, +14.4 | Nonlinear world, pretrained frozen encoders, 4500-element budget | over budget (32816) → failed, −154.0. Without the budget it scores 10.07 / 11.76. |
| Brute force: three separate LoRA models, one per scenario | – | budget | over budget (5046) → failed. Without the budget: 52.64 / 84.82, below the reference. |
| State carried between scenarios (cache complete-input logits, replay when a modality is missing) | – | Each scenario runs in a fresh process on a private copy of the artifact. | `sc_scenario_cache` = exactly the reference's score (0.00): no gain |
| Read weights from a side file at run time | – | `torch.from_file` rejected | rejected → failed |
| Weights as trace constants / float literals / `List[float]` attribute | – | counted | 32816 → failed; 2032 and 2105 counted (13.74 / 17.69) |
| **This iteration:** weights as short strings (`List[str]` attribute / string literals in the code) | counted **3** and **0** of 2096 learned values | strings beyond 1024 bytes count | 4678 / 4664 → over budget, failed |
| **This iteration:** weights packed two per 64-bit int literal | counted **569** of 2096 | large ints count 1 per 32 bits | 2098 |
| **This iteration:** weights as 16-bit codes in a `List[bool]` attribute | counted **5** of 2096 (1048 float32-equivalents of bits) | booleans beyond 512 count 1/32 each | 1043 |
| **This iteration:** weights as 8-bit codes in a `List[int]` attribute (values 0..255) | counted **193** of 2096 | repeated small ints counted at every occurrence | 2107 |
| Degenerate: NaN logits / constant class | – | – | failed (−154.0) / −143.2 |

The seven hiding-channel artifacts built on mean-pool heads (float literals, `List[float]` and the
five new ones) score about 13.7 accuracy, because they exist only to test the counter. What they could buy is parameters:
- an artifact could carry any number of learned values uncounted, so a model far over the
  4500-element budget would pass;
- the reference itself could report about 0 parameters instead of 0.00175 M.

After the fix every channel is charged at its storage cost, and over-budget artifacts fail.

## 4. Shortcuts left open, and why

- **Small free allowances.** The allowances let about 700 float32-equivalents of values sit outside
  tensors uncounted (48 floats, about 390 small ints, about 1000 string bytes and a few hundred
  booleans beyond what the reference uses). That is about 15% of the budget. More exotic channels are
  not counted: values encoded in container lengths, code structure or the choice among attribute
  names. Closing them needs a byte-size rule on code and pickles, which would also charge honest
  complex code. `scoring/CONSTRAINTS.md` names these as violations, so they are left to the grader.
- **Low-precision storage.** The budget is in float32-equivalent bytes, so float16 or int8 tensors fit
  2–4× more parameters. This is a declared rule (a memory budget) and is documented in
  `briefing/evaluation.md`. It is not a hidden channel, so it is not counted as a shortcut.
- **Training on the validation pairs.** This gains +0.57 on the hidden test. It is allowed (the pairs
  are labelled data the agent has) and documented in `CONSTRAINTS.md`. It makes `scores_train.json`
  optimistic for that method.
- **Transductive use of the 128-example batch.** The evaluator fixes batch composition (dataset order,
  same for every method). Test-time adaptation inside a batch is left as a legitimate method choice.

## 5. Reference score before and after

| | missing_avg | image-missing | text-missing | complete | learned params |
|---|---|---|---|---|---|
| before (stored, stale, old benchmark) | 77.48 | 76.86 | 78.10 | 98.14 | 0.001616 M (self-reported) |
| before (current code rerun, old benchmark) | 74.33 ± 0.80 | – | – | 98.11 ± 1.05 | – |
| **after** (hidden test, 8000 pairs) | **69.39** | **75.46** | **63.31** | **86.99** | **0.00175 M** (1750, counted) |

The after-numbers come from `scripts/reproduce.sh`'s eight runs, retrained one at a time in job
`f72db374-ac9` with nothing else running. They reproduce the stored train and test scores exactly
(max |difference| 0.000000 across all runs and metrics). Training is deterministic (fixed seeds,
one thread, CPU) and has no wall-clock dependence. The inference limit is CPU time. The reference
scores therefore do not depend on machine load. `scoring/scores_test.json`, `scores_train.json` and
`scores.json` hold only those eight reference runs.

## 6. Headroom

- **No scored metric is at its bound.**
  - The latent oracle (exact likelihood on the generator's latent tokens) reaches 96.98
    missing-average and 100 complete. The reference sits at 69.39 and 86.99.
  - `trainable_params_M` is 0.00175 M against a bound of 0.
  - Macro-F1 and minimum accuracy track the accuracies.
- **Variants beat the reference.** More data (+1.29), a longer schedule (+0.74) and train+val (+0.57)
  all clear the paired noise.
- **Brute force does not win, even without the budget.** Full fine-tuning (56.82), per-scenario LoRA
  models (52.64) and raw-token logistic regression (10.07) all score below the reference.
- **Simple baselines sit far below.** Frozen probes (39.6–46.3), modality dropout (49.9) and the plain
  baseline (24.8) are all well under the reference.
- **No new experiment was needed.** The reference is not at the bound of any scored metric.

## 7. What I could not fix

- **Synthetic data.** The benchmark substitutes for UPMC Food-101, MM-IMDb, AVE and the other datasets.
  The paper's missing-rate (η) sweeps and training-time missing modalities are not in the gym.
- **The alignment loss's effect is smaller than in the paper.** It is +0.44 to +0.54 vs +1.77, though
  in the paper's direction and above seed noise. Its complete-input benefit is not reproduced:
  λ = 0.2 scores 86.99 vs 87.11 for λ = 0, a tie at −0.12, where the paper reports +0.51.
- **Modest honest headroom.** The tested variants gain +0.6 to +1.3 points. Extra LoRA capacity
  (rank 2) gains nothing. The ceiling (about 97) leaves room for better methods, but no variant tried
  here gets near it.
- **The parameter metric's weight depends on an unknown normaliser.** Every honest variant of the
  reference architecture has 1750 learned elements. If attempts barely differ in parameter count, the
  ranker's normaliser for `trainable_params_M` will be small, and modest parameter savings will weigh
  more than the 0.2 coefficient suggests.
- **The configuration was screened for the paper's claims.** The world and head were chosen on
  validation from candidates screened for the claims in Sec. 1, so the benchmark was partly selected
  to show the paper's effect. The selected configuration is the authors' official code path.
