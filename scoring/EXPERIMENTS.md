# Experiment Overview

Both experiments are measured on the same hidden test pairs and the same submitted artifact, so a
method cannot specialise one model per experiment. Both also report the learned-parameter count,
because the problem asks for robustness at a small adaptation cost on top of frozen pretrained
encoders.

## paired_token_missing_modality_scaled

Tests the central stress case: classification when one of the two input modalities is absent at
inference time, after training on complete pairs. It reports the average of the two
single-modality-available settings, each direction separately, and the weaker of the two. A method
must work in both missing directions, not specialise to the easier one. Macro-F1 guards against
answers that collapse onto a few classes.

## paired_token_complete_modality_scaled

Tests whether robustness to missing inputs costs normal complete-input performance. This guards
against methods that over-specialise to the missing-modality cases and underperform when all
information is present.
