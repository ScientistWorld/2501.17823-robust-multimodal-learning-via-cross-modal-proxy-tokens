#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np


SLICE = "test"
SPLIT_SEED = 17823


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


def stratified_slice_indices(label: np.ndarray) -> np.ndarray:
    selected: list[np.ndarray] = []
    rng = np.random.default_rng(SPLIT_SEED)
    for cls in sorted(np.unique(label).tolist()):
        cls_indices = np.flatnonzero(label == cls)
        shuffled = cls_indices.copy()
        rng.shuffle(shuffled)
        midpoint = len(shuffled) // 2
        selected.append(shuffled[midpoint:])
    if not selected:
        raise ValueError("Cannot score an empty prediction file")
    return np.sort(np.concatenate(selected))


def slice_arrays(pred: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if pred.shape[0] != label.shape[0]:
        raise ValueError(f"Prediction and label lengths differ: {pred.shape[0]} vs {label.shape[0]}")
    indices = stratified_slice_indices(label)
    return pred[indices], label[indices]


def manifest_methods(outputs_dir: Path) -> list[str]:
    if not outputs_dir.exists():
        raise SystemExit(f"Outputs directory does not exist: {outputs_dir}")
    return sorted(
        path.name
        for path in outputs_dir.iterdir()
        if path.is_dir() and (path / f"{path.name}_manifest.json").is_file()
    )


def positional_methods(outputs_dir: Path, values: Iterable[str]) -> list[str]:
    methods = []
    for value in values:
        candidate = Path(value).name
        if (outputs_dir / candidate / f"{candidate}_manifest.json").is_file():
            methods.append(candidate)
    return methods


def methods_from_train_scores(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", {})
    methods: set[str] = set()
    for experiment in experiments.values():
        methods.update(experiment.get("results", {}).keys())
    return sorted(methods)


def select_methods(
    outputs_dir: Path,
    explicit: list[str] | None,
    positional: list[str],
    train_scores: Path,
) -> list[str]:
    if explicit:
        return explicit
    if positional:
        selected = positional_methods(outputs_dir, positional)
        if selected:
            return sorted(dict.fromkeys(selected))
        raise SystemExit(
            "No positional method names matched manifests under "
            f"{outputs_dir}; pass no method arguments to use train-score methods."
        )
    selected = methods_from_train_scores(train_scores)
    if selected:
        return selected
    return manifest_methods(outputs_dir)


def score_method(outputs_dir: Path, method: str) -> dict[str, dict[str, float]]:
    manifest_path = outputs_dir / method / f"{method}_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest for method '{method}': {manifest_path}")
    with manifest_path.open() as f:
        manifest = json.load(f)

    pred_files = manifest["prediction_files"]
    params_m = float(manifest["parameters"]["trainable_params_M"])

    complete_pred, complete_label = slice_arrays(*load_npz(Path(pred_files["complete"])))
    image_pred, image_label = slice_arrays(*load_npz(Path(pred_files["image_missing"])))
    text_pred, text_label = slice_arrays(*load_npz(Path(pred_files["text_missing"])))
    image_acc = accuracy(image_pred, image_label)
    text_acc = accuracy(text_pred, text_label)
    image_f1 = macro_f1(image_pred, image_label)
    text_f1 = macro_f1(text_pred, text_label)

    return {
        "upmc_food101_alignment_ablation_missing_scaled": {
            "missing_avg_accuracy": (image_acc + text_acc) / 2.0,
            "missing_avg_macro_f1": (image_f1 + text_f1) / 2.0,
            "missing_min_accuracy": min(image_acc, text_acc),
            "missing_direction_gap": direction_gap(image_acc, text_acc),
            "image_missing_accuracy": image_acc,
            "text_missing_accuracy": text_acc,
            "trainable_params_M": params_m,
        },
        "upmc_food101_alignment_ablation_complete_scaled": {
            "complete_accuracy": accuracy(complete_pred, complete_label),
            "complete_macro_f1": macro_f1(complete_pred, complete_label),
            "trainable_params_M": params_m,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("positional", nargs="*", help="Optional method names; checkpoint path arguments are ignored.")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs)
    methods = select_methods(outputs_dir, args.methods, args.positional, Path(args.train_scores))
    if not methods:
        raise SystemExit(f"No method manifests found under {outputs_dir}")

    results: dict[str, dict[str, dict[str, float]]] = {
        "upmc_food101_alignment_ablation_missing_scaled": {"results": {}},
        "upmc_food101_alignment_ablation_complete_scaled": {"results": {}},
    }
    for method in methods:
        method_scores = score_method(outputs_dir, method)
        for experiment, metrics in method_scores.items():
            results[experiment]["results"][method] = metrics

    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"experiments": results}
    with scores_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
