#!/usr/bin/env python3
"""Visible development evaluator (validation split in data/cmpt_val.npz).

Same contract as the hidden test: for every directory outputs/<method>/ it runs
outputs/<method>/model.ts (TorchScript, forward(a, b, missing) -> logits) in a
child process on the validation inputs for three scenarios (complete, image (A)
missing, text (B) missing; missing modalities are zeroed before the call),
computes every metric itself, and counts learned parameters from the artifact
(tensor storages that are not byte-exact copies of the frozen pretrained
weights, in float32-equivalent elements). Missing/broken artifacts, wrong
outputs, or more learned parameters than the budget score as failed (worst value
of every metric).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT = "model.ts"
BATCH = 128
PARAM_BUDGET = 4000
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"


def accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    return float((pred == label).mean() * 100.0)


def macro_f1(pred: np.ndarray, label: np.ndarray, n_classes: int) -> float:
    scores = []
    for c in range(n_classes):
        tp = float(np.sum((pred == c) & (label == c)))
        fp = float(np.sum((pred == c) & (label != c)))
        fn = float(np.sum((pred != c) & (label == c)))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(scores) * 100.0)


def worst_values() -> dict:
    budget_m = PARAM_BUDGET / 1e6
    return {
        MISSING_EXP: {
            "missing_avg_accuracy": 0.0,
            "missing_avg_macro_f1": 0.0,
            "missing_min_accuracy": 0.0,
            "missing_direction_gap": 100.0,
            "image_missing_accuracy": 0.0,
            "text_missing_accuracy": 0.0,
            "trainable_params_M": budget_m,
        },
        COMPLETE_EXP: {"complete_accuracy": 0.0, "complete_macro_f1": 0.0, "trainable_params_M": budget_m},
    }


def learned_elements(artifact: Path, frozen: set[str]) -> float:
    learned_bytes = 0
    with zipfile.ZipFile(artifact) as zf:
        for info in zf.infolist():
            leaf = info.filename.rsplit("/", 1)[-1]
            if not leaf.isdigit():
                continue
            data = zf.read(info)
            if hashlib.sha256(data).hexdigest() not in frozen:
                learned_bytes += len(data)
    return learned_bytes / 4.0


def load_val(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(data_dir / "cmpt_val.npz")
    return d["val_a"].astype(np.float32), d["val_b"].astype(np.float32), d["val_y"].astype(np.int64)


def child(artifact: str, data_dir: str, n_classes: int, out_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    xa, xb, _ = load_val(Path(data_dir))
    module = torch.jit.load(artifact, map_location="cpu")
    module.eval()
    n = xa.shape[0]
    preds = {}
    with torch.no_grad():
        for name, code in SCENARIOS:
            out = []
            for start in range(0, n, BATCH):
                idx = np.arange(start, start + BATCH) % n
                a = torch.from_numpy(xa[idx].copy())
                b = torch.from_numpy(xb[idx].copy())
                if code == 1:
                    a.zero_()
                if code == 2:
                    b.zero_()
                logits = module(a, b, torch.full((BATCH,), code, dtype=torch.long))
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (BATCH, n_classes):
                    raise RuntimeError("bad output shape")
                logits = logits.float()
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("non-finite logits")
                out.append(logits[: min(BATCH, n - start)].argmax(1).numpy().astype(np.int64))
            preds[name] = np.concatenate(out)
    np.savez(out_path, **preds)


def score(method_dir: Path, data_dir: Path, frozen: set[str], label: np.ndarray, n_classes: int) -> tuple[dict, str]:
    artifact = method_dir / ARTIFACT
    if not artifact.is_file():
        return worst_values(), f"missing {ARTIFACT}"
    if artifact.stat().st_size > MAX_ARTIFACT_BYTES:
        return worst_values(), "artifact too large"
    try:
        learned = learned_elements(artifact, frozen)
    except Exception as exc:
        return worst_values(), f"unreadable artifact: {exc}"
    if learned > PARAM_BUDGET:
        return worst_values(), f"learned parameters {learned:.0f} exceed budget {PARAM_BUDGET}"
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npz")
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", str(artifact), "--data-dir", str(data_dir),
             "--n-classes", str(n_classes), "--child-out", out_path],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not os.path.isfile(out_path):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
            return worst_values(), f"inference failed: {tail[0][:300]}"
        d = np.load(out_path)
        preds = {name: d[name] for name, _ in SCENARIOS if name in d.files}
    for name, _ in SCENARIOS:
        p = preds.get(name)
        if p is None or p.shape != label.shape or p.min() < 0 or p.max() >= n_classes:
            return worst_values(), f"invalid predictions for {name}"
    img = accuracy(preds["image_missing"], label)
    txt = accuracy(preds["text_missing"], label)
    pm = learned / 1e6
    res = {
        MISSING_EXP: {
            "missing_avg_accuracy": (img + txt) / 2.0,
            "missing_avg_macro_f1": (macro_f1(preds["image_missing"], label, n_classes) + macro_f1(preds["text_missing"], label, n_classes)) / 2.0,
            "missing_min_accuracy": min(img, txt),
            "missing_direction_gap": abs(img - txt),
            "image_missing_accuracy": img,
            "text_missing_accuracy": txt,
            "trainable_params_M": pm,
        },
        COMPLETE_EXP: {
            "complete_accuracy": accuracy(preds["complete"], label),
            "complete_macro_f1": macro_f1(preds["complete"], label, n_classes),
            "trainable_params_M": pm,
        },
    }
    return res, f"ok (learned params {learned:.0f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scoring/scores_train.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--fingerprints", default=str(HERE / "frozen_fingerprints.json"))
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--n-classes", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child(args.child, args.data_dir, args.n_classes, args.child_out)
        return

    data_dir = Path(args.data_dir)
    scores_path = Path(args.scores)
    if scores_path.exists():
        scores_path.unlink()
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    frozen = set(json.loads(Path(args.fingerprints).read_text())["sha256"])
    n_classes = int(json.loads((data_dir / "pretrained_encoders.json").read_text())["n_classes"])
    _, _, label = load_val(data_dir)
    outputs = Path(args.outputs)
    methods = sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs.is_dir() else []
    results = {MISSING_EXP: {"results": {}}, COMPLETE_EXP: {"results": {}}}
    for method in methods:
        try:
            res, status = score(outputs / method, data_dir, frozen, label, n_classes)
        except Exception as exc:
            res, status = worst_values(), f"evaluator error: {exc}"
        print(f"[val] {method}: {status}", flush=True)
        for exp, metrics in res.items():
            results[exp]["results"][method] = metrics
    payload = {"experiments": results}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
