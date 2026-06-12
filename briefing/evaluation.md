# Evaluation

## Metrics

The original image-text experiments report classification accuracy for UPMC Food-101 and macro/micro F1 for MM-IMDb. This packaged gym uses a scaled paired-token benchmark and reports accuracy for complete inputs, accuracy when modality A is missing, accuracy when modality B is missing, the average of the two missing-modality accuracies, macro F1 for complete inputs, and trainable parameter count in millions.

Higher accuracy and F1 are better. Lower trainable parameter count is better as a constraint metric.

## Baselines and Targets

The main scored comparison is between a weak missing-modality reference run and several stronger missing-modality robustness runs on the same benchmark. A successful method should improve single-modality inference accuracy while preserving complete-modality accuracy and keeping the trainable parameter budget small. The paper's closest reported full-scale reference is UPMC Food-101 Table 5, which measures the same missing-image, missing-text, and complete-input scenarios under a small hyperparameter sweep.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the baseline and proposed method, then run `scripts/evaluate.sh`. Evaluation reads saved prediction files under `outputs/*/predictions/` and writes `scoring/scores.json`; it does not import or run code from `method/`.
