# Progress

## What Works

- Read the paper and cloned the official CMPT repository into `method/Cross-Modal-Proxy-Tokens`.
- Implemented a compact reproduction in `method/cmpt_repro` with the paper's actual computation: per-modality CMPTs, rank-1 LoRA attention adapters, alignment loss, missing-modality gating, and additive fusion.
- Added a deterministic paired-modality benchmark generator in `data/generate_synthetic_cmpt.py`.
- Added an evaluator in `eval/evaluate_predictions.py` that scores saved predictions without importing `method/`.
- `python validate.py --reference-only` passes.
- First compute job completed successfully: `scripts/reproduce.sh` trained the no-proxy baseline and CMPT method, wrote predictions and `scoring/scores.json`, and passed `python validate.py --compare`.
- Revised the synthetic generator after the first job showed the initial benchmark was not discriminative. The new generator uses two latent factors with asymmetric direct/shadow evidence so a complete-input classifier can solve the task while missing-modality robustness requires recovering a proxy for the absent view.

## Results

- First smoke job on the initial synthetic data:
  - No-proxy baseline: 100.0% complete accuracy, 100.0% average missing-modality accuracy.
  - CMPT: 100.0% complete accuracy, 100.0% average missing-modality accuracy.
- Assessment: the method runs, but the result is not a valid core-claim reproduction because the baseline has no missing-modality degradation.

## Remaining

- Run the revised benchmark and compare CMPT against the no-proxy baseline.
- If CMPT improves missing-modality accuracy while maintaining complete-input accuracy, update the milestone to `core_claim`.
- If the baseline is still too strong, further adjust data difficulty without changing the CMPT algorithm.

## Issues

- The original datasets are large external corpora and are not bundled with the authors' repository.
- The login-node Python lacks NumPy, so data generation is deferred to the compute container after `environment/setup.sh` installs dependencies.
- The first synthetic benchmark was too easy because each individual modality was linearly separable.

## Deviations from Paper

- Data/resource scale: the paper evaluates on UPMC Food-101, MM-IMDb, KS, AVE, and CREMA-D. This first reproduction uses a deterministic synthetic paired-token classification benchmark because the original multimodal datasets are large external downloads and the minimum goal is to verify the algorithmic claim end to end.
- Model scale: the paper uses CLIP ViT/BERT or AST/ViT pretrained encoders. This reproduction uses smaller frozen transformer encoders with rank-1 LoRA in the same attention projections to keep the first experiment within a quick compute job.
- Algorithm: CMPTs, rank-1 LoRA adaptation, MSE proxy/class-token alignment, missing-modality gating, and additive fusion are preserved.
