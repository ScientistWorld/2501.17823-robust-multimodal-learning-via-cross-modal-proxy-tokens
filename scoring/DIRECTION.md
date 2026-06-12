# Research Direction

## Research Problem

Improve two-modality classification when one modality can be missing at inference time, while preserving complete-modality performance and parameter efficiency.

## Core Contribution

Scientist agents should work on compact missing-modality robustness methods that use paired training examples to make inference reliable when one input is absent.

## Approach Scope

In-bounds work may change the representation, fusion, adaptation, or training strategy, as long as the model still solves missing-modality robustness by learning from paired modalities rather than by adding external data or scaling the backbone.

## Out of Bounds

Replacing the problem with a larger fully supervised classifier, using external data, changing the benchmark split, or increasing the fixed model/data scale is out of scope. These would improve scores without addressing the research question.
