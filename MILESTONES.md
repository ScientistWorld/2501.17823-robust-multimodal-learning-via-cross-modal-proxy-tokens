# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-12 16:45] - none
- Read the paper and identified the CMPT algorithm: proxy tokens, LoRA-adapted frozen encoders, alignment loss, gating, and additive fusion.
- Cloned the official author repository and added a compact reproduction implementation plus evaluation scripts.
- Prepared the first compute job; no method run has completed yet.

### [2026-06-12 17:05] - method_runs
- First GPU smoke job completed successfully.
- The compact CMPT implementation trained end to end, saved predictions, wrote `scoring/scores.json`, and passed `python validate.py --compare`.
- The benchmark was too easy: both CMPT and the no-proxy baseline reached 100% under missing modalities, so this does not yet support the core robustness claim.

## Stop Justification
- Not stopped.
