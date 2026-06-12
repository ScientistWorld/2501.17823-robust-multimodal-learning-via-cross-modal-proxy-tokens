# Experiment Overview

## paired_token_missing_modality_scaled

Tests whether a two-input classifier handles the central stress case: classification when one of the two input modalities is absent at inference time. The experiment averages the two single-modality-available settings and also reports each missing direction separately, so methods must work for both missing cases rather than specializing to one.

## paired_token_complete_modality_scaled

Tests whether robustness to missing inputs comes without destroying normal complete-input classification performance. This guards against methods that over-specialize to missing-modality cases but underperform when all information is present.
