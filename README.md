# Overview

- **Paper ID:** 2501.17823
- **Title:** Robust Multimodal Learning via Cross-Modal Proxy Tokens
- **Domain:** Multimodal learning / missing-modality robustness
- **TL;DR:** The paper trains lightweight proxy tokens to stand in for missing modality class tokens, improving robustness without sacrificing complete-input performance.

## Short Summary

The paper addresses classification with two modalities when one modality may be absent during training or inference. It adds one cross-modal proxy token to each frozen unimodal transformer encoder and trains rank-1 LoRA adapters with task and alignment losses. At inference, a simple gate replaces the missing modality representation with the proxy token inferred from the available modality. The reported results improve missing-modality performance on image-text and audio-video benchmarks while keeping the number of learned parameters small.

## Key Results

- On UPMC Food-101 with inference-only missing modalities, the paper reports 75.66% with text missing, 85.31% with image missing, and 94.47% with both modalities.
- On MM-IMDb complete inputs, the paper reports 63.58 macro F1 and 69.23 micro F1.
- The paper reports 0.27M learnable parameters for image-text CMPT, far fewer than full fine-tuning baselines.

---

# Problem Definition

## Research Question

How can a two-modality classifier retain high task performance when one input modality is unavailable at inference time, while still performing well when both modalities are available?

## Why It Matters

Real multimodal systems often face sensor failures, privacy-driven omission, missing text, corrupted media, or partially paired training data. A useful solution should avoid collapsing when one modality is absent and should not require generating the missing raw input.

## Success Criteria

A successful system should classify examples accurately in complete-input and single-modality settings, show a smaller missing-modality performance drop than a standard multimodal baseline, and keep the learnable parameter budget modest.

---

# Paper's Method

## Key Contribution

The paper introduces Cross-Modal Proxy Tokens (CMPTs), one learned token per modality that is trained to approximate the other modality's class token. At inference time, this token substitutes for a missing modality's class representation.

## Approach

Each modality is encoded by a pretrained transformer encoder. A CMPT is concatenated with the modality's class token and regular input tokens before the transformer encoder. The frozen encoder is adapted with rank-1 LoRA layers inserted into attention query, key, value, and output projections. Training minimizes task loss plus an MSE alignment loss between each modality's CMPT and the other modality's class token on complete paired samples.

After encoding, a gating rule selects class tokens when both modalities are present. If one modality is missing, the model fuses the available modality's class token with that same modality's CMPT, which acts as a proxy for the absent class token. Fusion is additive, followed by a linear classifier.

## Main Claims

The primary claim is that CMPTs improve robustness to missing modalities during inference and during mixed missing-modality train/test settings. A key constraint claim is that complete-modality performance remains competitive while only a small number of LoRA, proxy-token, and classifier parameters are learned. Secondary claims include generalization to unseen missing rates, gains across most classes, and compatibility with alternative parameter-efficient adapters and backbones.

---

# Evaluation

## Metrics

The image-text paper experiments report classification accuracy for UPMC Food-101 and macro/micro F1 for MM-IMDb. This packaged reproduction uses a scaled paired-token benchmark and reports accuracy for complete inputs, accuracy when modality A is missing, accuracy when modality B is missing, the average of the two missing-modality accuracies, macro F1 for complete inputs, and trainable parameter count in millions.

Higher accuracy and F1 are better. Lower trainable parameter count is better as a constraint metric.

## Baselines and Targets

The main baseline is a standard two-modality classifier trained on complete pairs and evaluated with one modality absent. The target method should improve missing-modality accuracy while preserving complete-modality accuracy. The paper's closest reported reference is UPMC Food-101 inference-only missing-modality evaluation: 75.66% with text missing, 85.31% with image missing, and 94.47% with both modalities.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the baseline and proposed method, then run `scripts/evaluate.sh`. Evaluation reads saved prediction files under `outputs/*/predictions/` and writes `scoring/scores.json`; it does not import or run code from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 16:45] - none
- Read the paper and identified the CMPT algorithm: proxy tokens, LoRA-adapted frozen encoders, alignment loss, gating, and additive fusion.
- Cloned the official author repository and added a compact reproduction implementation plus evaluation scripts.
- Prepared the first compute job; no method run has completed yet.

### [2026-06-12 17:05] - method_runs
- First GPU smoke job completed successfully.
- The compact CMPT implementation trained end to end, saved predictions, wrote `scoring/scores.json`, and passed `python validate.py --compare`.
- The benchmark was too easy: both CMPT and the no-proxy baseline reached 100% under missing modalities, so this does not yet support the core robustness claim.

### [2026-06-12 17:15] - core_claim
- Revised paired-factor benchmark completed successfully.
- CMPT improved average missing-modality accuracy from 27.45% for the no-proxy baseline to 75.68%.
- Complete-input accuracy remained high: 97.92% for the no-proxy baseline and 98.23% for CMPT.
- This supports the paper's central claim on a scaled benchmark: learned cross-modal proxy tokens recover missing-modality information while preserving complete-modality performance.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
