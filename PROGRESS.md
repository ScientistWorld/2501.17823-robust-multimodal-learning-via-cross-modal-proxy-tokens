# Progress

## What Works

- Read the paper and cloned the official CMPT repository into `method/Cross-Modal-Proxy-Tokens`.
- Implemented a compact reproduction in `method/cmpt_repro` with the paper's actual computation: per-modality CMPTs, rank-1 LoRA attention adapters, alignment loss, missing-modality gating, and additive fusion.
- Updated the compact reproduction after integrity review so simulated missing modalities are replaced by zero placeholders before encoding, and the alignment loss is computed without detached CLS targets on complete-modality samples.
- Added a deterministic paired-modality benchmark generator in `data/generate_synthetic_cmpt.py`.
- Added an evaluator in `eval/evaluate_predictions.py` that scores saved predictions without importing `method/`.
- Audited the scoring setup and replaced the synthetic-only reference baseline with the paper-reported UPMC Food-101 alignment-loss ablation: CMPT with `lambda = 0.0` versus CMPT with `lambda = 0.2`.
- `python validate.py --reference-only` passes.
- First compute job completed successfully: `scripts/reproduce.sh` trained the no-proxy baseline and CMPT method, wrote predictions and `scoring/scores.json`, and passed `python validate.py --compare`.
- Revised the synthetic generator after the first job showed the initial benchmark was not discriminative. The new generator uses two latent factors with asymmetric direct/shadow evidence so a complete-input classifier can solve the task while missing-modality robustness requires recovering a proxy for the absent view.
- Second compute job completed successfully on the revised benchmark and supports the core claim.
- Continuation audit job completed successfully after replacing the synthetic-only reference with the paper-reported UPMC Food-101 alignment ablation. `python validate.py --compare` passes on the corrected scoring contract.
- Expanded the scoring contract from the two-point alignment ablation to the full UPMC Food-101 Table 5 alignment-weight sweep (`lambda = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5`) and corrected the missing-modality direction names so `image_missing_accuracy` means image is absent and `text_missing_accuracy` means text is absent.
- Continuation audit restored `core_claim`: the compact implementation preserves the CMPT algorithmic steps, evaluation reads saved predictions without importing `method/`, and the current two-method scores are generated artifacts rather than paper-copy values.
- Added `baseline/README.md` to make the no-alignment baseline deliverable explicit; the runnable baseline remains `scripts/baseline.sh`.
- Job `1d2fd051-536` completed the expanded six-weight alignment sweep and refreshed `scoring/scores.json`; `python validate.py --compare` passed.

## Results

- First smoke job on the initial synthetic data:
  - No-proxy baseline: 100.0% complete accuracy, 100.0% average missing-modality accuracy.
  - CMPT: 100.0% complete accuracy, 100.0% average missing-modality accuracy.
- Assessment: the method runs, but the result is not a valid core-claim reproduction because the baseline has no missing-modality degradation.
- Revised paired-factor benchmark:
  - No-proxy baseline: 97.92% complete accuracy, 97.95% complete macro F1, 27.45% average missing-modality accuracy.
  - CMPT: 98.23% complete accuracy, 98.19% complete macro F1, 75.68% average missing-modality accuracy.
  - Missing-modality gain: +48.23 percentage points for CMPT over the no-proxy baseline.
- Assessment: this supports the central claim at scaled size: CMPT improves robustness when a modality is absent without degrading complete-input classification.
- Corrected paper-ablation comparison on the same scaled benchmark before the full sweep expansion:
  - CMPT without alignment (`lambda = 0.0`): 98.65% complete accuracy, 98.67% complete macro F1, 73.33% average missing-modality accuracy.
  - CMPT with alignment (`lambda = 0.2`): 98.23% complete accuracy, 98.19% complete macro F1, 75.68% average missing-modality accuracy.
  - Missing-modality gain from alignment: +2.34 percentage points, with complete-modality performance still near 98%.
- Expanded six-weight alignment sweep on the scaled benchmark:
  - `lambda = 0.0` (`cmpt_no_align`): 73.33% average missing-modality accuracy, 98.65% complete accuracy.
  - `lambda = 0.1` (`cmpt_lam01`): 75.26% average missing-modality accuracy, 98.75% complete accuracy.
  - `lambda = 0.2` (`cmpt`): 75.68% average missing-modality accuracy, 98.23% complete accuracy.
  - `lambda = 0.3` (`cmpt_lam03`): 75.05% average missing-modality accuracy, 98.12% complete accuracy.
  - `lambda = 0.4` (`cmpt_lam04`): 76.04% average missing-modality accuracy, 98.02% complete accuracy.
  - `lambda = 0.5` (`cmpt_lam05`): 75.05% average missing-modality accuracy, 97.60% complete accuracy.
- Assessment: all positive alignment weights improve missing-modality accuracy over the `lambda = 0.0` baseline on this scaled benchmark, while complete-input accuracy remains high. This extends the core claim beyond the minimum two-point comparison.

## Current Milestone

- `core_claim_plus`. The saved six-weight scaled sweep supports the central missing-modality robustness claim and extends it across multiple alignment weights. The latest source includes a fidelity patch for missing-modality placeholders and alignment gradients; `scripts/run.sh` regenerates all prediction artifacts from scratch for future reruns.

## Remaining

- Higher milestones would require reproducing more of the paper's original benchmark matrix on UPMC Food-101, MM-IMDb, KS, AVE, and CREMA-D or adding more scaled settings.
- The packaged environment is usable for future agents to optimize the same scaled missing-modality robustness targets under the documented constraints.

## Issues

- The original datasets are large external corpora and are not bundled with the authors' repository.
- The login-node Python lacks NumPy, so data generation is deferred to the compute container after `environment/setup.sh` installs dependencies.
- The first synthetic benchmark was too easy because each individual modality was linearly separable.
- The original multimodal datasets were not downloaded in this reproduction; the completed claim is based on a documented scaled substitute.
- Audit found that the prior `reference.json` used synthetic calibrated numbers instead of paper-reported numbers. This has been fixed by using the paper's UPMC Food-101 alignment ablation as the reference comparison.
- The scaled model has far fewer trainable parameters than the paper's CLIP/BERT setting; this is documented as a model-scale deviation, not an algorithmic change.
- The scored artifacts are from the completed scaled sweep, while the latest source includes an additional fidelity patch. Future reruns should use `scripts/run.sh`, which now clears old outputs before reproducing and evaluating.

## Deviations from Paper

- Data/resource scale: the paper evaluates on UPMC Food-101, MM-IMDb, KS, AVE, and CREMA-D. This first reproduction uses a deterministic synthetic paired-token classification benchmark because the original multimodal datasets are large external downloads and the minimum goal is to verify the algorithmic claim end to end.
- Model scale: the paper uses CLIP ViT/BERT or AST/ViT pretrained encoders. This reproduction uses smaller frozen transformer encoders with rank-1 LoRA in the same attention projections to keep the first experiment within a quick compute job.
- Algorithm: CMPTs, rank-1 LoRA adaptation, MSE proxy/class-token alignment, missing-modality gating, and additive fusion are preserved.

## Final hardening (iteration 11, 2026-12-06)

- The benchmark, hidden test and reference were rebuilt; see `HARDENING.md`. Agents submit one TorchScript artifact per method. The hidden test runs it on 8000 hidden pairs generated in `eval/test/`, counts learned parameters from the artifact (budget 4500) and gives failed runs the worst values.
- The method uses the paper's training settings and the authors' official Food-101 output path, on frozen pretrained encoders.
- Reference (`cmpt`, hidden test): 69.39 missing-average / 86.99 complete accuracy with 1750 learned parameters. λ = 0: 68.95 / 87.11. Modality dropout: 49.87 / 82.41. No-CMPT baseline: 24.77 / 84.82.
- The reference reruns exactly from `scripts/reproduce.sh`, and `python validate.py --post-design` passes.
