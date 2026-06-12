# Evaluation Targets

## Primary: upmc_food101_alignment_ablation_missing_scaled
Tests whether a multimodal classifier remains accurate when either modality is absent at inference time across the paper's UPMC Food-101 alignment-weight sweep.
- **Metric**: `missing_avg_accuracy` (higher is better)
- **Directional metrics**: `image_missing_accuracy`, `text_missing_accuracy` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: upmc_food101_alignment_ablation_complete_scaled
Tests whether the same alignment-weight sweep preserves high performance when both modalities are present.
- **Metric**: `complete_accuracy` (higher is better)
- **Secondary metric**: `complete_macro_f1` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`
