# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-12 16:48] - core_claim
- Completed a scaled CMPT reproduction on a paired-token benchmark.
- The implemented method preserves the paper's core computation: CMPT tokens, rank-1 LoRA attention adapters, alignment loss, missing-modality gating, and additive fusion.
- Prior completed jobs showed CMPT improves missing-modality accuracy over the no-alignment baseline while preserving high complete-modality accuracy.

### [2026-06-12 16:48] - core_claim
- Expanded the reference contract to the full UPMC Food-101 Table 5 alignment-weight sweep and corrected image/text missing-direction naming.
- Prepared a follow-up compute job to run the additional alignment weights before considering `core_claim_plus`.

### [2026-06-12 17:04] - core_claim
- Continued from the reset audit state and restored `core_claim` after verifying the implementation is the actual CMPT algorithm, evaluation is independent of `method/`, and existing scores come from saved predictions.
- Found that the expanded alignment-sweep results were not yet present in `scores.json`; prepared a resubmission to generate them.

### [2026-06-12 17:05] - core_claim_plus
- Job `1d2fd051-536` completed the full scaled alignment-weight sweep for `lambda = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5`.
- Every positive alignment weight improved average missing-modality accuracy over the no-alignment CMPT baseline while preserving high complete-input accuracy.
- `python validate.py --compare` passed, including import separation and evaluator-output checks.

### [2026-06-12 17:20] - core_claim_plus
- Completed final verification for gym readiness.
- Fixed method-agnostic documentation, generic experiment names, stale derived scoring metrics, and tracking for the small benchmark data file.
- `python validate.py --compare` passed after verification fixes.

### [2026-06-12 17:28] - method_runs
- Integrity audit found the prior scaled run did not explicitly apply missing-modality placeholders before encoding and detached the alignment targets.
- Updated the compact CMPT implementation to compute alignment only on complete-modality samples, keep alignment gradients through both CLS targets, and zero placeholder tokens for missing modalities.
- Changed `scripts/run.sh` to regenerate prediction artifacts from scratch before evaluation; a new compute job is required before restoring `core_claim`.
