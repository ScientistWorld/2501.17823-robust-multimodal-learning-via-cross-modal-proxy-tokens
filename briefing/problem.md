# Problem Definition

## Research Question

How can a two-modality classifier retain high task performance when one input modality is unavailable at inference time, while still performing well when both modalities are available?

## Why It Matters

Real multimodal systems often face sensor failures, privacy-driven omission, missing text, corrupted media, or partially paired training data. A useful solution should avoid collapsing when one modality is absent and should not require generating the missing raw input.

## Success Criteria

A successful system should classify examples accurately in complete-input and single-modality settings, show a smaller missing-modality performance drop than a standard multimodal baseline, and keep the learnable parameter budget modest.
