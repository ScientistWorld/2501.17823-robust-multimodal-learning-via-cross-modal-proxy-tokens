# Evaluation Targets

## Primary: upmc_food101_alignment_ablation_missing_scaled
Tests whether a multimodal classifier remains accurate when either modality is absent at inference time.
- **Metric**: `missing_avg_accuracy` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: upmc_food101_alignment_ablation_complete_scaled
Tests whether the same system preserves high performance when both modalities are present.
- **Metric**: `complete_accuracy` (higher is better)
- **Secondary metric**: `complete_macro_f1` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`
