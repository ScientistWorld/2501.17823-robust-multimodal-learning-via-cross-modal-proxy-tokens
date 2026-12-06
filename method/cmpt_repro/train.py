#!/usr/bin/env python3
"""Train CMPT (or its paper ablations) and export the TorchScript artifact.

Paper settings (Sec. 4.2 / Table 6, image-text): AdamW (eps 1e-8, weight decay
0.02), lr 1e-3, batch 8, 10 epochs, polynomial decay (power 0.9) with the first
5 epochs as linear warm-up starting at 0.1 x lr, LoRA rank 1 / alpha 1 /
dropout 0.1, lambda = 0.2. Modality dropout follows the official code: every
training sample independently uses both modalities, drops A, or drops B with
equal probability; a dropped modality is replaced by its zero placeholder.

Output: <output-dir>/model.ts, a traced module forward(a, b, missing) -> logits
(see briefing/evaluation.md for the contract), plus train_summary.json.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from method.cmpt_repro.model import InferenceWrapper, build_model, count_trainable

EXPORT_BATCH = 128


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_npz(path: Path, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = np.load(path)
    a = torch.tensor(d[f"{prefix}_a"].astype(np.float32))
    b = torch.tensor(d[f"{prefix}_b"].astype(np.float32))
    y = torch.tensor(d[f"{prefix}_y"].astype(np.int64))
    return a, b, y


def apply_placeholders(a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    keep_a = (missing != 1).to(a.dtype).reshape(-1, 1, 1)
    keep_b = (missing != 2).to(b.dtype).reshape(-1, 1, 1)
    return a * keep_a, b * keep_b


def lr_factor(it: int, warmup_iters: int, max_iters: int, ratio: float, power: float) -> float:
    if it < warmup_iters:
        return ratio + (1.0 - ratio) * it / max(1, warmup_iters)
    alpha = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    return max(0.0, 1.0 - alpha) ** power


@torch.no_grad()
def evaluate(model: nn.Module, a: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    model.eval()
    out = {}
    for name, code in (("complete", 0), ("image_missing", 1), ("text_missing", 2)):
        miss = torch.full((a.shape[0],), code, dtype=torch.long)
        aa, bb = apply_placeholders(a, b, miss)
        preds = []
        for i in range(0, a.shape[0], 512):
            preds.append(model.infer(aa[i:i + 512], bb[i:i + 512], miss[i:i + 512]).argmax(1))
        out[name] = float((torch.cat(preds) == y).float().mean() * 100.0)
    out["missing_avg"] = (out["image_missing"] + out["text_missing"]) / 2.0
    return out


def export(model: nn.Module, path: Path, a_example: torch.Tensor, b_example: torch.Tensor) -> None:
    model.eval()
    wrapper = InferenceWrapper(model).eval()
    g = torch.Generator().manual_seed(123)
    idx = torch.randint(0, a_example.shape[0], (EXPORT_BATCH,), generator=g)
    miss = torch.arange(EXPORT_BATCH) % 3
    ea, eb = apply_placeholders(a_example[idx], b_example[idx], miss)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (ea, eb, miss), check_trace=False)
    torch.jit.save(traced, str(path))
    # Self-check: reload and compare with the eager model on a different batch.
    loaded = torch.jit.load(str(path), map_location="cpu")
    idx2 = torch.randint(0, a_example.shape[0], (EXPORT_BATCH,), generator=g)
    miss2 = torch.randint(0, 3, (EXPORT_BATCH,), generator=g)
    ca, cb = apply_placeholders(a_example[idx2], b_example[idx2], miss2)
    with torch.no_grad():
        ref = wrapper(ca, cb, miss2)
        got = loaded(ca, cb, miss2)
    err = float((ref - got).abs().max())
    if not err < 1e-4:
        raise RuntimeError(f"exported TorchScript disagrees with the eager model (max abs err {err})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--train-npz", default=None, help="default: <data-dir>/cmpt_train.npz")
    ap.add_argument("--extra-train-npz", default=None, help="optional additional training split with the same keys")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--use-cmpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--modality-dropout", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--alignment-weight", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--warmup-epochs", type=float, default=5.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--power", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--lora-rank", type=int, default=1)
    ap.add_argument("--lora-alpha", type=float, default=1.0)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--head", choices=("paper", "official"), default="official",
                    help="official: authors' Food-101 code path (trainable modality norms, mean fusion); "
                         "paper: Eq. 4/5 as printed (frozen final norm, sum fusion)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a, b, y = load_npz(Path(args.train_npz) if args.train_npz else data_dir / "cmpt_train.npz", "train")
    if args.extra_train_npz:
        extra = Path(args.extra_train_npz)
        prefix = "train" if "train_a" in np.load(extra).files else "val"
        ea, eb, ey = load_npz(extra, prefix)
        a, b, y = torch.cat([a, ea]), torch.cat([b, eb]), torch.cat([y, ey])
    va, vb, vy = load_npz(data_dir / "cmpt_val.npz", "val")

    model = build_model(data_dir, use_cmpt=args.use_cmpt, rank=args.lora_rank, alpha=args.lora_alpha,
                        dropout=args.lora_dropout, head=args.head)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    n = a.shape[0]
    iters_per_epoch = n // args.batch_size  # drop_last, as in the official loader
    max_iters = (args.epochs + 1) * iters_per_epoch  # official: (num_epoch + 1) * iters
    warmup_iters = int(round(args.warmup_epochs * iters_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: lr_factor(it, warmup_iters, max_iters, args.warmup_ratio, args.power)
    )
    gen = torch.Generator().manual_seed(args.seed)
    ce = nn.CrossEntropyLoss()
    history = []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot_ce = tot_al = 0.0
        for it in range(iters_per_epoch):
            idx = perm[it * args.batch_size:(it + 1) * args.batch_size]
            xa, xb, yb = a[idx], b[idx], y[idx]
            if args.modality_dropout:
                missing = torch.randint(0, 3, (idx.shape[0],), generator=gen)
            else:
                missing = torch.zeros(idx.shape[0], dtype=torch.long)
            xa, xb = apply_placeholders(xa, xb, missing)
            logits, align = model(xa, xb, missing)
            loss_ce = ce(logits, yb)
            loss = loss_ce + args.alignment_weight * align if args.use_cmpt else loss_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_ce += float(loss_ce.detach())
            tot_al += float(align.detach())
        val = evaluate(model, va, vb, vy)
        history.append({"epoch": epoch + 1, "ce": tot_ce / iters_per_epoch, "align": tot_al / iters_per_epoch, **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch={epoch + 1} ce={tot_ce / iters_per_epoch:.4f} align={tot_al / iters_per_epoch:.4f} "
              f"val_complete={val['complete']:.2f} val_missing_avg={val['missing_avg']:.2f}", flush=True)

    export(model, out_dir / "model.ts", va, vb)
    summary = {
        "args": vars(args),
        "trainable_params": count_trainable(model),
        "final_val": history[-1] if history else {},
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
