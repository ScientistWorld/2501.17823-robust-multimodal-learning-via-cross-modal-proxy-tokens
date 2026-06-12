# Research Direction

## Research Problem

Improve two-modality classification when one modality can be missing at inference time, while preserving complete-modality performance and parameter efficiency.

## Core Contribution

The paper's contribution is learning compact cross-modal representations that can stand in for an absent modality's class-level feature. Scientist agents should work on better missing-modality representation substitution or alignment within this problem family.

## Approach Scope

In-bounds work may change the proxy representation, alignment objective, gating rule, parameter-efficient adaptation strategy, or training schedule, as long as the model still solves missing-modality robustness by learning from paired modalities rather than by adding external data or scaling the backbone.

## Out of Bounds

Replacing the problem with a larger fully supervised classifier, ensembling separate unimodal specialists without a cross-modal missing-modality mechanism, using external data, or changing the benchmark split is out of scope. These would improve scores without addressing the paper's research question.
