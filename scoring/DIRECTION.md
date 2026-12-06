# Research Direction

## Research Problem

Improve two-modality classification when one modality can be entirely missing at inference time.
Do this while keeping complete-modality performance, and with a small number of learned parameters
on top of frozen pretrained unimodal encoders.

## Core Contribution

Work on compact missing-modality robustness methods. They should learn from paired training examples
how to make reliable predictions when only one modality is available. They should do this by adapting
frozen pretrained encoders, not by retraining large models.

## Approach Scope

In bounds: changes to the representation, fusion, adaptation, training objective, training schedule
or training strategy. Any architecture whose learned values fit the 4500-element budget is allowed,
including using the frozen encoders in new ways. Every method is scored on the same hidden pairs,
under the same contract and parameter count.

## Out of Bounds

- External data, or attempts to reconstruct the hidden test set or its generator.
- Exceeding the learned-parameter budget, including by hiding learned values where the counter does
  not look.
- Editing the evaluators or the frozen encoder file to change what is counted.
- Models that carry information between calls or scenarios, or read files at run time.
- Training separate fully trained models per scenario beyond the budget. This is the brute force
  that the parameter constraint rules out.
