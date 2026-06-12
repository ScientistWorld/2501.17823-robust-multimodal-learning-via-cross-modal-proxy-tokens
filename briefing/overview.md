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
