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

### [2026-06-12 00:00] - method_runs
- Continuation audit reset the milestone one level down and found the prior reference file used calibrated synthetic values.
- Replaced the scored comparison with the paper-reported UPMC Food-101 alignment ablation, then prepared a new job to rerun the scaled benchmark with `lambda = 0.0` and `lambda = 0.2`.

### [2026-06-12 16:45] - core_claim
- Corrected ablation job completed successfully and passed `python validate.py --compare`.
- On the scaled benchmark, CMPT with alignment (`lambda = 0.2`) improved average missing-modality accuracy from 73.33% to 75.68% over the no-alignment CMPT ablation, while both complete-modality scores remained high.
