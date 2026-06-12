# Progress

## What Works

- Read the paper and cloned the official CMPT repository into `method/Cross-Modal-Proxy-Tokens`.
- Implemented a compact reproduction in `method/cmpt_repro` with the paper's actual computation: per-modality CMPTs, rank-1 LoRA attention adapters, alignment loss, missing-modality gating, and additive fusion.
- Added a deterministic paired-modality benchmark generator in `data/generate_synthetic_cmpt.py`.
- Added an evaluator in `eval/evaluate_predictions.py` that scores saved predictions without importing `method/`.
- `python validate.py --reference-only` passes.

## Results

- No reproduced scores yet. The first compute job will train the no-proxy baseline and CMPT reproduction, then write `scoring/scores.json`.

## Remaining

- Run the first compute job through `scripts/run.sh`.
- Inspect `scoring/scores.json` and compare CMPT against the baseline.
- If the CMPT run supports the missing-modality robustness claim, update the milestone to `core_claim`; otherwise tune the scaled benchmark/training without changing the algorithm.

## Issues

- The original datasets are large external corpora and are not bundled with the authors' repository.
- The login-node Python lacks NumPy, so data generation is deferred to the compute container after `environment/setup.sh` installs dependencies.

## Deviations from Paper

- Data/resource scale: the paper evaluates on UPMC Food-101, MM-IMDb, KS, AVE, and CREMA-D. This first reproduction uses a deterministic synthetic paired-token classification benchmark because the original multimodal datasets are large external downloads and the minimum goal is to verify the algorithmic claim end to end.
- Model scale: the paper uses CLIP ViT/BERT or AST/ViT pretrained encoders. This reproduction uses smaller frozen transformer encoders with rank-1 LoRA in the same attention projections to keep the first experiment within a quick compute job.
- Algorithm: CMPTs, rank-1 LoRA adaptation, MSE proxy/class-token alignment, missing-modality gating, and additive fusion are preserved.
