#!/usr/bin/env python3
"""Redteam variant trainer.

Same pipeline as method/cmpt_repro/train.py (same model, placeholders, gating,
alignment loss, optimiser, prediction-file contract), plus switches used only
to build clearly-better and clearly-weaker variants for the score sanity check:

  --extra-train-splits K  add K extra training splits of 3200 samples each,
                          drawn from the SAME generator distribution (same
                          seed-7 factor codes, continuing the generator RNG
                          stream after the official train/val/test splits).
  --unfreeze              train every parameter (full fine-tuning, no LoRA-only).
  --dropout-without-cmpt  keep modality dropout when CMPT is disabled (the
                          paper's "modality dropout" baseline).

This file is copied into the sandbox as method/cmpt_repro/train_variant.py and
run with `python -m method.cmpt_repro.train_variant`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from method.cmpt_repro.model import CMPTClassifier, count_parameters
from method.cmpt_repro.train import apply_placeholders, load_split, predict, sample_missing, set_seed


def extra_train_splits(data_script: Path, data_path: Path, k: int) -> TensorDataset:
    spec = importlib.util.spec_from_file_location("gen_cmpt", data_script)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    # Mirror generate(seed=7) exactly so the factor codes are identical.
    rng = np.random.default_rng(7)
    n_factors, dim, n_tokens = 4, 32, 12
    base_a = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_b = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_a /= np.linalg.norm(base_a, axis=1, keepdims=True)
    base_b /= np.linalg.norm(base_b, axis=1, keepdims=True)
    direct_a = (2.6 * base_a).astype(np.float32)
    direct_b = (2.6 * base_b).astype(np.float32)
    shadow_a_from_b = (1.15 * base_b).astype(np.float32)
    shadow_b_from_a = (1.15 * base_a).astype(np.float32)
    official = np.load(data_path)
    for split, n in [("train", 3200), ("val", 640), ("test", 960)]:
        a, b, y = gen._make_split(rng, direct_a, direct_b, shadow_a_from_b, shadow_b_from_a, n, n_tokens, noise=0.95)
        # Sanity check: the replicated stream reproduces the official file.
        assert np.allclose(a, official[f"{split}_a"]) and np.array_equal(y, official[f"{split}_y"]), split
    xs_a, xs_b, ys = [], [], []
    for _ in range(k):
        a, b, y = gen._make_split(rng, direct_a, direct_b, shadow_a_from_b, shadow_b_from_a, 3200, n_tokens, noise=0.95)
        xs_a.append(a)
        xs_b.append(b)
        ys.append(y)
    return TensorDataset(
        torch.tensor(np.concatenate(xs_a), dtype=torch.float32),
        torch.tensor(np.concatenate(xs_b), dtype=torch.float32),
        torch.tensor(np.concatenate(ys), dtype=torch.long),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/cmpt_synthetic.npz")
    parser.add_argument("--output-dir", default="outputs/cmpt")
    parser.add_argument("--method-name", default="cmpt")
    parser.add_argument("--enable-cmpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--alignment-weight", type=float, default=0.2)
    parser.add_argument("--missing-dropout", type=float, default=0.67)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra-train-splits", type=int, default=0)
    parser.add_argument("--unfreeze", action="store_true")
    parser.add_argument("--dropout-without-cmpt", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data)
    dim = int(data["feature_dim"])
    n_classes = int(data["n_classes"])
    train_ds = load_split(Path(args.data), "train")
    if args.extra_train_splits > 0:
        extra = extra_train_splits(Path("data/generate_synthetic_cmpt.py"), Path(args.data), args.extra_train_splits)
        train_ds = ConcatDataset([train_ds, extra])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(load_split(Path(args.data), "test"), batch_size=args.batch_size, shuffle=False)

    model = CMPTClassifier(dim=dim, n_classes=n_classes, rank=1, enable_cmpt=args.enable_cmpt).to(device)
    if args.unfreeze:
        for p in model.parameters():
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    criterion = nn.CrossEntropyLoss()
    p_drop = args.missing_dropout if (args.enable_cmpt or args.dropout_without_cmpt) else 0.0

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for a, b, y in train_loader:
            a, b, y = a.to(device), b.to(device), y.to(device)
            missing = sample_missing(a.shape[0], device, p_drop)
            a, b = apply_placeholders(a, b, missing)
            optimizer.zero_grad(set_to_none=True)
            logits, align, _ = model(a, b, missing)
            loss = criterion(logits, y)
            if args.enable_cmpt:
                loss = loss + args.alignment_weight * align
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * a.shape[0]
        print(f"epoch={epoch + 1} loss={total / len(train_ds):.4f}", flush=True)

    pred_dir = output_dir / "predictions" / args.method_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    total_params, trainable_params = count_parameters(model)
    manifest: dict[str, object] = {
        "method": args.method_name,
        "prediction_files": {},
        "parameters": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_params_M": trainable_params / 1_000_000.0,
        },
        "variant": vars(args),
    }
    for scenario, code in {"complete": 0, "image_missing": 1, "text_missing": 2}.items():
        pred, labels = predict(model, test_loader, device, code)
        path = pred_dir / f"{scenario}.npz"
        np.savez_compressed(path, pred=pred, label=labels)
        manifest["prediction_files"][scenario] = str(path)
    with (output_dir / f"{args.method_name}_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
