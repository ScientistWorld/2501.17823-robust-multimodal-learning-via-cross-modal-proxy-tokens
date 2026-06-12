#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from method.cmpt_repro.model import CMPTClassifier, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(path: Path, split: str) -> TensorDataset:
    data = np.load(path)
    a = torch.tensor(data[f"{split}_a"], dtype=torch.float32)
    b = torch.tensor(data[f"{split}_b"], dtype=torch.float32)
    y = torch.tensor(data[f"{split}_y"], dtype=torch.long)
    return TensorDataset(a, b, y)


def sample_missing(batch_size: int, device: torch.device, p: float) -> torch.Tensor:
    draw = torch.rand(batch_size, device=device)
    missing = torch.zeros(batch_size, dtype=torch.long, device=device)
    missing[(draw >= (1.0 - p)) & (draw < (1.0 - p / 2.0))] = 1
    missing[draw >= (1.0 - p / 2.0)] = 2
    return missing


def apply_placeholders(a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the paper's placeholder convention before encoding missing inputs."""
    a = a.clone()
    b = b.clone()
    a[missing == 1] = 0.0
    b[missing == 2] = 0.0
    return a, b


@torch.no_grad()
def predict(model: CMPTClassifier, loader: DataLoader, device: torch.device, missing_code: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for a, b, y in loader:
        a = a.to(device)
        b = b.to(device)
        missing = torch.full((a.shape[0],), missing_code, dtype=torch.long, device=device)
        a, b = apply_placeholders(a, b, missing)
        logits, _, _ = model(a, b, missing)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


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
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data)
    dim = int(data["feature_dim"])
    n_classes = int(data["n_classes"])
    train_loader = DataLoader(load_split(Path(args.data), "train"), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(load_split(Path(args.data), "test"), batch_size=args.batch_size, shuffle=False)

    model = CMPTClassifier(dim=dim, n_classes=n_classes, rank=1, enable_cmpt=args.enable_cmpt).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for a, b, y in train_loader:
            a = a.to(device)
            b = b.to(device)
            y = y.to(device)
            missing = sample_missing(a.shape[0], device, args.missing_dropout if args.enable_cmpt else 0.0)
            a, b = apply_placeholders(a, b, missing)
            optimizer.zero_grad(set_to_none=True)
            logits, align, _ = model(a, b, missing)
            loss = criterion(logits, y)
            if args.enable_cmpt:
                loss = loss + args.alignment_weight * align
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * a.shape[0]
        print(f"epoch={epoch + 1} loss={total / len(train_loader.dataset):.4f}", flush=True)

    pred_dir = output_dir / "predictions" / args.method_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    scenarios = {"complete": 0, "image_missing": 1, "text_missing": 2}
    manifest: dict[str, object] = {"method": args.method_name, "prediction_files": {}, "parameters": {}}
    total_params, trainable_params = count_parameters(model)
    manifest["parameters"] = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_params_M": trainable_params / 1_000_000.0,
    }
    for scenario, code in scenarios.items():
        pred, labels = predict(model, test_loader, device, code)
        path = pred_dir / f"{scenario}.npz"
        np.savez_compressed(path, pred=pred, label=labels)
        manifest["prediction_files"][scenario] = str(path)

    torch.save(model.state_dict(), output_dir / f"{args.method_name}.pt")
    with (output_dir / f"{args.method_name}_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
