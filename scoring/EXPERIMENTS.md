# Experiment Overview

## upmc_food101_alignment_ablation_missing_scaled

Tests whether the reproduced system handles the paper's central stress case: classification when one of two input modalities is absent at inference time. The experiment compares the paper's reported UPMC Food-101 alignment-loss sweep on a scaled paired-token benchmark, averages the two single-modality-available settings, and also reports each missing direction separately.

## upmc_food101_alignment_ablation_complete_scaled

Tests whether robustness to missing inputs comes without destroying normal complete-input classification performance. This mirrors the complete-modality row of the paper's alignment-loss sweep and guards against methods that over-specialize to missing-modality cases but underperform when all information is present.
