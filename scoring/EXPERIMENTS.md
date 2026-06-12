# Experiment Overview

## synthetic_missing_modality

Tests whether the reproduced system handles the paper's central stress case: classification when one of two input modalities is absent at inference time. The experiment averages the two single-modality-available settings and also reports each direction separately.

## synthetic_complete_modality

Tests whether robustness to missing inputs comes without destroying normal complete-input classification performance. This guards against methods that over-specialize to missing-modality cases but underperform when all information is present.
