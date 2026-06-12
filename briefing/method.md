# Paper's Method

## Key Contribution

The paper introduces Cross-Modal Proxy Tokens (CMPTs), one learned token per modality that is trained to approximate the other modality's class token. At inference time, this token substitutes for a missing modality's class representation.

## Approach

Each modality is encoded by a pretrained transformer encoder. A CMPT is concatenated with the modality's class token and regular input tokens before the transformer encoder. The frozen encoder is adapted with rank-1 LoRA layers inserted into attention query, key, value, and output projections. Training minimizes task loss plus an MSE alignment loss between each modality's CMPT and the other modality's class token on complete paired samples.

After encoding, a gating rule selects class tokens when both modalities are present. If one modality is missing, the model fuses the available modality's class token with that same modality's CMPT, which acts as a proxy for the absent class token. Fusion is additive, followed by a linear classifier.

## Main Claims

The primary claim is that CMPTs improve robustness to missing modalities during inference and during mixed missing-modality train/test settings. A key constraint claim is that complete-modality performance remains competitive while only a small number of LoRA, proxy-token, and classifier parameters are learned. Secondary claims include generalization to unseen missing rates, gains across most classes, and compatibility with alternative parameter-efficient adapters and backbones.
