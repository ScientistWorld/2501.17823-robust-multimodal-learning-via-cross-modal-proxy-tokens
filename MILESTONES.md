# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 00:00] - none
- Read the CMPT paper and identified the core missing-modality robustness claim.
- Found and inspected the official Cross-Modal-Proxy-Tokens repository.

### [2026-06-12 00:00] - method_runs
- Implemented a compact CMPT reproduction with per-modality proxy tokens, rank-1 LoRA attention adapters, MSE alignment, paper-style gating, and additive fusion.
- Verified the method and no-proxy baseline run end to end through `scripts/reproduce.sh`.

### [2026-06-12 00:00] - core_claim
- Ran the revised paired-token benchmark where the no-proxy baseline degrades under missing modalities.
- CMPT improved average missing-modality accuracy from 27.45% to 75.68% while preserving complete-modality accuracy around 98%, supporting the central claim at scaled size.
