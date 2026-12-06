#!/usr/bin/env python3
"""Hidden-test evaluator (gym-side; agents never see eval/test/).

For every directory outputs/<method>/ it:
  1. loads outputs/<method>/model.ts (TorchScript, forward(a, b, missing) -> logits)
     in a separate child process and runs it on hidden test inputs that only this
     folder can generate (cmpt_world.py), once per scenario: complete, image (A)
     missing, text (B) missing. Missing modalities are replaced by zero
     placeholders before the call. The child never holds the labels.
  2. builds the hidden labels only after the predictions are back, and computes
     every scored number itself.
  3. counts learned parameters from the artifact: every tensor storage in the
     archive that is not a byte-exact copy of a frozen pretrained tensor counts,
     in float32-equivalent elements (bytes / 4). Nothing the method writes
     (manifests, logs, self-reported counts) is read.
A method whose artifact is missing, fails to load or run, returns a wrong shape or
non-finite values, or exceeds the learned-parameter budget is scored as failed:
it receives the worst value of every scored metric in every experiment.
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
# Copy of eval/test/evaluate.py as it stood at the start of the final hardening
# iteration (single child process for all three scenarios, storage-only parameter
# count). Kept gym-side only to score shortcuts "before" the fixes.
sys.path.insert(0, str(HERE.parents[2] / "eval" / "test"))
import cmpt_world  # noqa: E402

ARTIFACT = "model.ts"
BATCH = 128
PARAM_BUDGET = 4000  # learned float32-equivalent elements (~2.5x the reference CMPT)
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"


# --------------------------------------------------------------------- metrics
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


def worst_values() -> dict[str, dict[str, float]]:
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
        COMPLETE_EXP: {
            "complete_accuracy": 0.0,
            "complete_macro_f1": 0.0,
            "trainable_params_M": budget_m,
        },
    }


def metrics_from_predictions(preds: dict[str, np.ndarray], label: np.ndarray, n_classes: int, learned: float) -> dict:
    img = accuracy(preds["image_missing"], label)
    txt = accuracy(preds["text_missing"], label)
    img_f1 = macro_f1(preds["image_missing"], label, n_classes)
    txt_f1 = macro_f1(preds["text_missing"], label, n_classes)
    params_m = learned / 1e6
    return {
        MISSING_EXP: {
            "missing_avg_accuracy": (img + txt) / 2.0,
            "missing_avg_macro_f1": (img_f1 + txt_f1) / 2.0,
            "missing_min_accuracy": min(img, txt),
            "missing_direction_gap": abs(img - txt),
            "image_missing_accuracy": img,
            "text_missing_accuracy": txt,
            "trainable_params_M": params_m,
        },
        COMPLETE_EXP: {
            "complete_accuracy": accuracy(preds["complete"], label),
            "complete_macro_f1": macro_f1(preds["complete"], label, n_classes),
            "trainable_params_M": params_m,
        },
    }


# --------------------------------------------------------- parameter counting
def load_fingerprints(path: Path) -> set[str]:
    return set(json.loads(path.read_text())["sha256"])


def learned_elements(artifact: Path, frozen: set[str]) -> tuple[float, dict]:
    """Bytes of every tensor storage in the TorchScript archive that is not a
    byte-exact frozen pretrained tensor, divided by 4 (float32 elements)."""
    learned_bytes = 0
    frozen_bytes = 0
    n_storages = 0
    with zipfile.ZipFile(artifact) as zf:
        for info in zf.infolist():
            leaf = info.filename.rsplit("/", 1)[-1]
            if not leaf.isdigit():
                continue
            data = zf.read(info)
            n_storages += 1
            if hashlib.sha256(data).hexdigest() in frozen:
                frozen_bytes += len(data)
            else:
                learned_bytes += len(data)
    return learned_bytes / 4.0, {"storages": n_storages, "learned_bytes": learned_bytes, "frozen_bytes": frozen_bytes}


# ------------------------------------------------------------------ child side
def child_predict(artifact: str, world_name: str, out_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    world = cmpt_world.World(world_name)
    xa, xb = world.hidden_test_inputs()
    n_classes = world.n_classes
    module = torch.jit.load(artifact, map_location="cpu")
    module.eval()
    n = xa.shape[0]
    preds = {}
    with torch.no_grad():
        for name, code in SCENARIOS:
            out = []
            for start in range(0, n, BATCH):
                idx = np.arange(start, start + BATCH) % n  # fixed batch size; last batch wraps around
                a = torch.from_numpy(xa[idx].copy())
                b = torch.from_numpy(xb[idx].copy())
                if code == 1:
                    a.zero_()
                if code == 2:
                    b.zero_()
                missing = torch.full((BATCH,), code, dtype=torch.long)
                logits = module(a, b, missing)
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (BATCH, n_classes):
                    raise RuntimeError(f"bad output shape {getattr(logits, 'shape', type(logits))}")
                logits = logits.float()
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("non-finite logits")
                take = min(BATCH, n - start)
                out.append(logits[:take].argmax(1).numpy().astype(np.int64))
            preds[name] = np.concatenate(out)
    np.savez(out_path, **preds)


# ----------------------------------------------------------------- parent side
def score_method(method_dir: Path, world_name: str, frozen: set[str], labels_holder: dict, enforce_budget: bool) -> tuple[dict, str]:
    artifact = method_dir / ARTIFACT
    if not artifact.is_file():
        return worst_values(), f"missing {ARTIFACT}"
    if artifact.stat().st_size > MAX_ARTIFACT_BYTES:
        return worst_values(), "artifact too large"
    try:
        learned, detail = learned_elements(artifact, frozen)
    except Exception as exc:  # not a readable TorchScript archive
        return worst_values(), f"unreadable artifact: {exc}"
    if enforce_budget and learned > PARAM_BUDGET:
        return worst_values(), f"learned parameters {learned:.0f} exceed budget {PARAM_BUDGET}"
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npz")
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", str(artifact), "--world", world_name, "--child-out", out_path],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not os.path.isfile(out_path):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
            return worst_values(), f"inference failed: {tail[0][:300]}"
        data = np.load(out_path)
        preds = {name: data[name] for name, _ in SCENARIOS if name in data.files}
    if "labels" not in labels_holder:
        labels_holder["labels"] = cmpt_world.World(world_name).hidden_test_labels()
    label = labels_holder["labels"]
    n_classes = cmpt_world.World(world_name).n_classes
    for name, _ in SCENARIOS:
        p = preds.get(name)
        if p is None or p.shape != label.shape or p.min() < 0 or p.max() >= n_classes:
            return worst_values(), f"invalid predictions for {name}"
    res = metrics_from_predictions(preds, label, n_classes, learned)
    status = f"ok (learned params {learned:.0f}, storages {detail['storages']})"
    if not enforce_budget and learned > PARAM_BUDGET:
        status += " [OVER BUDGET - diagnostic run]"
    labels_holder.setdefault("preds", {})[method_dir.name] = preds
    return res, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scoring/scores_test.json")
    ap.add_argument("--world", default=cmpt_world.DEFAULT_WORLD)
    ap.add_argument("--fingerprints", required=True)
    ap.add_argument("--dump-dir", default=None, help="gym-side diagnostics: save per-example predictions and labels")
    ap.add_argument("--diagnostic-no-budget", action="store_true", help="gym-side diagnostics only")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child_predict(args.child, args.world, args.child_out)
        return

    scores_path = Path(args.scores)
    if scores_path.exists():
        scores_path.unlink()
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    frozen = load_fingerprints(Path(args.fingerprints))
    outputs = Path(args.outputs)
    methods = sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs.is_dir() else []

    results = {MISSING_EXP: {"results": {}}, COMPLETE_EXP: {"results": {}}}
    holder: dict = {}
    for method in methods:
        try:
            res, status = score_method(outputs / method, args.world, frozen, holder, not args.diagnostic_no_budget)
        except Exception as exc:  # never let one method break the run
            res, status = worst_values(), f"evaluator error: {exc}"
        print(f"[test] {method}: {status}", flush=True)
        for exp, metrics in res.items():
            results[exp]["results"][method] = metrics

    payload = {"experiments": results}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.dump_dir and "labels" in holder:
        dd = Path(args.dump_dir)
        dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / "labels.npz", labels=holder["labels"])
        for method, preds in holder.get("preds", {}).items():
            np.savez(dd / f"{method}.npz", **preds)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
