# Robust Multimodal Learning via Cross-Modal Proxy Tokens

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.17823"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.17823-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.17823](https://arxiv.org/abs/2501.17823) |
|:---|:---|
| **Domain** | Multimodal learning / missing-modality robustness |
| **TL;DR** | The paper trains lightweight proxy tokens to stand in for missing modality class tokens, improving robustness without sacrificing complete-input performance. |

## Summary

The paper addresses classification with two modalities when one modality may be absent during training or inference. It adds one cross-modal proxy token to each frozen unimodal transformer encoder and trains rank-1 LoRA adapters with task and alignment losses. At inference, a simple gate replaces the missing modality representation with the proxy token inferred from the available modality. The reported results improve missing-modality performance on image-text and audio-video benchmarks while keeping the number of learned parameters small.

## Problem

How can a two-modality classifier retain high task performance when one input modality is unavailable at inference time, while still performing well when both modalities are available?

## The paper's method

The paper introduces Cross-Modal Proxy Tokens (CMPTs), one learned token per modality that is trained to approximate the other modality's class token. At inference time, this token substitutes for a missing modality's class representation.

## Key results of the paper

- On UPMC Food-101 with inference-only missing modalities, the paper reports 75.66% with text missing, 85.31% with image missing, and 94.47% with both modalities.
- On MM-IMDb complete inputs, the paper reports 63.58 macro F1 and 69.23 micro F1.
- The paper reports 0.27M learnable parameters for image-text CMPT, far fewer than full fine-tuning baselines.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +64.6 |
| `gpt-5.6-terra-xhigh` | +20.1 |
| `MiniMax-M3-xhigh` | -306.4 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.17823 --mode innovate --agent claude-code
sw evaluate 2501.17823
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

