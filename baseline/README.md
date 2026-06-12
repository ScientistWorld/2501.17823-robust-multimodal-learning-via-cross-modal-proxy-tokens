# Baseline

The scored baseline is the paper's alignment-loss ablation: CMPT training with
the same proxy tokens, rank-1 LoRA adapters, modality dropout, gating, and
fusion, but with alignment weight `lambda = 0.0`.

Run it with:

```bash
bash scripts/baseline.sh
```

The script writes `outputs/cmpt_no_align/` and then scores the saved
predictions through `scripts/evaluate.sh`.
