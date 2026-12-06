# Evaluation Targets

All targets are measured by running each `outputs/<method>/model.ts` on the hidden test pairs
(`scripts/evaluate_test.sh`). The same measurement on the validation split is
`bash scripts/evaluate_train.sh` (or `bash scripts/evaluate.sh`).

## Primary: paired_token_missing_modality_scaled (weight 0.7)
Tests whether a two-modality classifier stays accurate when either modality is entirely absent at
inference time.
- **Metric**: `missing_avg_accuracy` (higher is better); reference 69.39 on the hidden test
- **Secondary metrics**: `missing_avg_macro_f1`, `missing_min_accuracy`, `image_missing_accuracy`,
  `text_missing_accuracy` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better), counted from the artifact. More than
  4500 learned elements fails the run.

## Constraint: paired_token_complete_modality_scaled (weight 0.3)
Tests whether the same model keeps its performance when both modalities are present.
- **Metric**: `complete_accuracy` (higher is better); reference 86.99 on the hidden test
- **Secondary metric**: `complete_macro_f1` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)

## Failure rule
A missing, broken, contract-violating or over-budget artifact is a failed run. It gets the worst
value of every metric above in both experiments.
