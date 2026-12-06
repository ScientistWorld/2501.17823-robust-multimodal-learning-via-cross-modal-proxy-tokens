# Baselines

Three baselines run on the same frozen pretrained encoders, data, optimisation recipe and artifact
contract as the reference run (`cmpt`):

| run | what it is (paper reference) |
|---|---|
| `cmpt_no_align` | the paper's method without its alignment loss (`lambda = 0`, paper Table 5) |
| `modality_dropout` | no proxy tokens; random modality dropout during training (paper Sec. 4.6.1) |
| `no_cmpt_baseline` | no proxy tokens and no modality dropout (the paper's Sec. 4.6.1 "baseline") |

Run them with:

```bash
bash scripts/baseline.sh            # all three, or name some of them
```

Each writes `outputs/<name>/model.ts`, and the script then scores every output with
`scripts/evaluate.sh`. Hidden-test scores (missing-average / complete accuracy):
`cmpt_no_align` 68.95 / 87.11, `modality_dropout` 49.87 / 82.41, `no_cmpt_baseline` 24.77 / 84.82,
against 69.39 / 86.99 for the reference `cmpt`.
