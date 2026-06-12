# Evaluation Targets

## Primary: paired_token_missing_modality_scaled
Tests whether a multimodal classifier remains accurate when either modality is absent at inference time.
- **Metric**: `missing_avg_accuracy` (higher is better)
- **Directional metrics**: `image_missing_accuracy`, `text_missing_accuracy` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: paired_token_complete_modality_scaled
Tests whether the same submission preserves high performance when both modalities are present.
- **Metric**: `complete_accuracy` (higher is better)
- **Secondary metric**: `complete_macro_f1` (higher is better)
- **Constraint metric**: `trainable_params_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh`
