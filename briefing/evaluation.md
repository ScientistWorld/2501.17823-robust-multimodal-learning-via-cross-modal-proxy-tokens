# Evaluation

## Benchmark

A scaled, synthetic stand-in for an image-text classification task. Every example is a pair of
token sets, one per modality: modality **A** ("image") and modality **B** ("text"). Each modality is
16 tokens of dimension 32. There are 16 classes, and each modality alone carries only part of the
label evidence. The original image-text experiments report accuracy on UPMC Food-101 and macro/micro
F1 on MM-IMDb. This gym reports accuracy and macro F1 on the paired-token benchmark.

Files under `data/` (tracked in git):

| file | content |
|---|---|
| `data/cmpt_train.npz` | `train_a`, `train_b` (6000 × 16 × 32, float16), `train_y` (6000 labels in 0..15) |
| `data/cmpt_val.npz` | `val_a`, `val_b`, `val_y`: 2000 validation pairs from the same distribution |
| `data/pretrained_encoders.npz` | frozen pretrained token encoders, one per modality (`a.*`, `b.*`), float32 |
| `data/pretrained_encoders.json` | architecture of those encoders and the weight-key format |

The encoders were pretrained on large unimodal corpora, before the paired task existed. They play the
role of the pretrained unimodal backbones of a real multimodal system. The **hidden test set** is
8000 pairs from the same distribution. Neither the pairs nor the process that generates them are in
the workspace.

## Inference scenarios

Every method is scored in three scenarios on the same inputs:

- **complete**: both modalities present;
- **image missing**: modality A absent at inference, only B available;
- **text missing**: modality B absent at inference, only A available.

A missing modality's tokens are replaced by zeros before the model is called. The model is told which
scenario it is in.

## Submission contract

For each method, write one TorchScript file `outputs/<method>/model.ts` (made with `torch.jit.trace`
or `torch.jit.script`, saved with `torch.jit.save`) with

```
forward(a: Tensor[128, 16, 32] float32, b: Tensor[128, 16, 32] float32, missing: Tensor[128] int64) -> Tensor[128, 16]
```

- `missing` is 0 (complete), 1 (A / image missing) or 2 (B / text missing), constant within a call.
- The output holds logits; the prediction is the arg-max. It must be finite, with exactly this shape.
- Batches always contain 128 examples (the last batch wraps around to the start).
- Each scenario runs in its own fresh process, on CPU with one thread, under a CPU-time limit of
  1800 CPU-seconds per scenario. Nothing carries over from one scenario to another.
- The module may not read files at run time (`torch.from_file` is rejected). The artifact may be at
  most 64 MB.
- Nothing else in `outputs/<method>/` is read: no manifests, logs or self-reported numbers.

Every directory under `outputs/` is scored. A directory whose artifact is missing, fails to load or
run, breaks the contract or exceeds the parameter budget is scored as a **failed run**: it gets the
worst value of every metric in every experiment (accuracies and F1 0, `trainable_params_M` = budget).

## Learned parameters and the budget

The evaluator counts learned parameters from the artifact itself, in float32-equivalent elements:

- every tensor storage in the archive that is **not** a byte-exact copy of a tensor in
  `data/pretrained_encoders.npz` counts as bytes / 4. Frozen encoder weights are free only while they
  stay byte-identical float32 copies;
- values stored outside tensors also count: numbers, booleans and strings in the pickled module state,
  and numeric, boolean and string literals in the TorchScript code. Small allowances cover the shapes,
  indices, eps constants and attribute names of an ordinary model: 64 float literals, 512 small int
  literals, 1024 bytes of strings and 512 booleans. Beyond these, a value counts 1 element per number
  (1 per 32 bits for large or hex integers), 1 per 4 string bytes and 1 per 32 booleans.

The budget is **4500** learned elements per artifact. An artifact over the budget is a failed run.
Within the budget, fewer learned parameters score better (`trainable_params_M`, in millions).

## Metrics

| experiment | weight | metric | direction |
|---|---|---|---|
| `paired_token_missing_modality_scaled` | 0.7 | `missing_avg_accuracy` (primary): mean of the two missing-modality accuracies | higher |
| | | `missing_avg_macro_f1`: mean macro-F1 over the two missing scenarios | higher |
| | | `missing_min_accuracy`: the lower of the two missing-modality accuracies | higher |
| | | `image_missing_accuracy`, `text_missing_accuracy` | higher |
| | | `trainable_params_M` | lower |
| `paired_token_complete_modality_scaled` | 0.3 | `complete_accuracy` (primary) | higher |
| | | `complete_macro_f1` | higher |
| | | `trainable_params_M` | lower |

Coefficients are in `scoring/reference.json`. A method is ranked by the weighted sum of its
per-metric improvements over the reference run.

## Scripts

- `bash scripts/evaluate_train.sh` scores every `outputs/<method>/model.ts` on the validation split and
  writes `scoring/scores_train.json`. It applies the same contract, scenarios, parameter count and
  budget as the hidden test.
- `bash scripts/evaluate.sh` gives the same numbers in `scoring/scores.json`.
- The hidden test (`scripts/evaluate_test.sh`, run by the gym with no arguments) scores every
  `outputs/<method>/model.ts` on the hidden pairs and writes `scoring/scores_test.json`.
- `bash scripts/reproduce.sh` retrains the reference runs from scratch on CPU.

## Reference and noise

The reference is the `cmpt` run. On the hidden test it scores 69.39 average missing-modality
accuracy (image missing 75.46, text missing 63.31) and 86.99 complete accuracy, with 1750 learned
parameters. It scores alike on validation (69.20 / 86.25). The other reference runs and baselines
are in `scoring/scores_test.json`. One hidden-test example is worth 0.0125 accuracy points. Across
training seeds, the reference's missing-average accuracy varies by about 0.15 points (SD) and its
complete accuracy by about 0.01 points.
