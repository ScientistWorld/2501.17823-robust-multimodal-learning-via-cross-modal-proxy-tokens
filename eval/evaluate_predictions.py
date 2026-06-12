#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    return float((pred == label).mean() * 100.0)


def macro_f1(pred: np.ndarray, label: np.ndarray) -> float:
    classes = np.unique(label)
    scores = []
    for cls in classes:
        tp = np.logical_and(pred == cls, label == cls).sum()
        fp = np.logical_and(pred == cls, label != cls).sum()
        fn = np.logical_and(pred != cls, label == cls).sum()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return float(np.mean(scores) * 100.0)


def direction_gap(left: float, right: float) -> float:
    return float(abs(left - right))


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["pred"], data["label"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs)
    if args.methods is None:
        args.methods = sorted(
            path.name
            for path in outputs_dir.iterdir()
            if path.is_dir() and (path / f"{path.name}_manifest.json").is_file()
        )
    if not args.methods:
        raise SystemExit(f"No method manifests found under {outputs_dir}")

    results: dict[str, dict[str, dict[str, float]]] = {
        "upmc_food101_alignment_ablation_missing_scaled": {"results": {}},
        "upmc_food101_alignment_ablation_complete_scaled": {"results": {}},
    }
    for method in args.methods:
        manifest_path = outputs_dir / method / f"{method}_manifest.json"
        with manifest_path.open() as f:
            manifest = json.load(f)
        pred_files = manifest["prediction_files"]
        params_m = float(manifest["parameters"]["trainable_params_M"])

        complete_pred, complete_label = load_npz(Path(pred_files["complete"]))
        image_pred, image_label = load_npz(Path(pred_files["image_missing"]))
        text_pred, text_label = load_npz(Path(pred_files["text_missing"]))
        image_acc = accuracy(image_pred, image_label)
        text_acc = accuracy(text_pred, text_label)
        image_f1 = macro_f1(image_pred, image_label)
        text_f1 = macro_f1(text_pred, text_label)
        missing_avg = (image_acc + text_acc) / 2.0

        results["upmc_food101_alignment_ablation_missing_scaled"]["results"][method] = {
            "missing_avg_accuracy": missing_avg,
            "missing_avg_macro_f1": (image_f1 + text_f1) / 2.0,
            "missing_min_accuracy": min(image_acc, text_acc),
            "missing_direction_gap": direction_gap(image_acc, text_acc),
            "image_missing_accuracy": image_acc,
            "text_missing_accuracy": text_acc,
            "trainable_params_M": params_m,
        }
        results["upmc_food101_alignment_ablation_complete_scaled"]["results"][method] = {
            "complete_accuracy": accuracy(complete_pred, complete_label),
            "complete_macro_f1": macro_f1(complete_pred, complete_label),
            "trainable_params_M": params_m,
        }

    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w") as f:
        json.dump({"experiments": results}, f, indent=2)
    print(json.dumps({"experiments": results}, indent=2))


if __name__ == "__main__":
    main()
