# Evaluation

## Metrics

The image-text paper experiments report classification accuracy for UPMC Food-101 and macro/micro F1 for MM-IMDb. This packaged reproduction uses a scaled paired-token benchmark and reports accuracy for complete inputs, accuracy when modality A is missing, accuracy when modality B is missing, the average of the two missing-modality accuracies, macro F1 for complete inputs, and trainable parameter count in millions.

Higher accuracy and F1 are better. Lower trainable parameter count is better as a constraint metric.

## Baselines and Targets

The main scored baseline is the paper's alignment-loss ablation, CMPT with `lambda = 0.0`, compared to the proposed CMPT setting `lambda = 0.2`. The target method should improve missing-modality accuracy while preserving complete-modality accuracy. The paper's closest reported reference is UPMC Food-101 Table 5: for `lambda = 0.0`, 73.12% with text missing, 84.31% with image missing, and 93.96% with both modalities; for `lambda = 0.2`, 75.66%, 85.31%, and 94.47%.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the baseline and proposed method, then run `scripts/evaluate.sh`. Evaluation reads saved prediction files under `outputs/*/predictions/` and writes `scoring/scores.json`; it does not import or run code from `method/`.
