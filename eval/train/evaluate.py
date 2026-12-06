#!/usr/bin/env python3
"""Visible development evaluator (validation split in data/cmpt_val.npz).

Same contract and scoring rules as the hidden test: for every directory
outputs/<method>/ it runs outputs/<method>/model.ts (TorchScript,
forward(a, b, missing) -> logits) on the validation inputs for three scenarios
(complete, image (A) missing, text (B) missing; missing modalities are zeroed
before the call), each scenario in its own fresh child process, computes every
metric itself, and counts learned parameters from the artifact: tensor storages
that are not byte-exact copies of the frozen pretrained weights (float32-equivalent
elements) plus numbers stored outside tensors (pickled attributes, numeric
literals in the TorchScript code beyond a small allowance, long string literals).
Missing/broken artifacts, artifacts that read files at run time, wrong outputs,
or more learned parameters than the budget score as failed (worst value of every
metric).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT = "model.ts"
BATCH = 128
_CFG = HERE / "gym_config.json"
PARAM_BUDGET = int(json.loads(_CFG.read_text())["param_budget"]) if _CFG.is_file() else 4000
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
CHILD_TIMEOUT_S = 1800
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"
CODE_FLOAT_ALLOWANCE = 64
CODE_INT_ALLOWANCE = 512
LONG_STRING = 64
FORBIDDEN_CODE = ("from_file",)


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


def worst_values(budget: int) -> dict:
    budget_m = budget / 1e6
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


# ------------------------------------------------------------ parameter count
class _Opaque:
    pass


class _Generic:
    def __init__(self, *args, **kw):
        self.args, self.kw, self.state = args, kw, None

    def __setstate__(self, state):
        self.state = state


def _tensor_stub(*_args):
    return _Opaque()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name.startswith("_rebuild"):
            return _tensor_stub
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        return type(name, (_Generic,), {})

    def persistent_load(self, pid):
        return _Opaque()


def _numbers(obj, seen: set) -> tuple[int, int]:
    if id(obj) in seen:
        return 0, 0
    seen.add(id(obj))
    if obj is None or isinstance(obj, bool) or isinstance(obj, _Opaque):
        return 0, 0
    if isinstance(obj, (int, float)):
        return 1, 0
    if isinstance(obj, (str, bytes, bytearray)):
        return 0, (len(obj) if len(obj) > LONG_STRING else 0)
    if isinstance(obj, dict):
        items = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
    elif isinstance(obj, _Generic):
        items = list(getattr(obj, "args", ())) + list(getattr(obj, "kw", {}).values()) + [getattr(obj, "state", None)]
    else:
        items = list(getattr(obj, "__dict__", {}).values())
    n = s = 0
    for it in items:
        a, b = _numbers(it, seen)
        n, s = n + a, s + b
    return n, s


_FLOAT = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
_INT = re.compile(r"(?<![\w.])\d+(?![\w.])")
_STR = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")


def learned_elements(artifact: Path, frozen: set[str]) -> float:
    learned_bytes = pickled = long_chars = floats = ints = 0
    bad = []
    with zipfile.ZipFile(artifact) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.rsplit("/", 1)[-1].isdigit():
                data = zf.read(info)
                if hashlib.sha256(data).hexdigest() not in frozen:
                    learned_bytes += len(data)
            elif name.endswith(".pkl") and not name.endswith(".debug_pkl"):
                n, s = _numbers(_Unpickler(io.BytesIO(zf.read(info))).load(), set())
                pickled, long_chars = pickled + n, long_chars + s
            elif name.endswith(".py") and "/code/" in f"/{name}":
                text = zf.read(info).decode("utf-8", errors="replace")
                bad += [w for w in FORBIDDEN_CODE if w in text]
                long_chars += sum(len(x) - 2 for x in _STR.findall(text) if len(x) - 2 > LONG_STRING)
                bare = _STR.sub('""', text)
                floats += len(_FLOAT.findall(bare))
                ints += len(_INT.findall(_FLOAT.sub(" ", bare)))
    if bad:
        raise ValueError(f"artifact code uses forbidden operation(s) {sorted(set(bad))}")
    return (learned_bytes / 4.0 + pickled + long_chars / 4.0
            + max(0, floats - CODE_FLOAT_ALLOWANCE) + max(0, ints - CODE_INT_ALLOWANCE))


# ------------------------------------------------------------------- running
def load_val(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(data_dir / "cmpt_val.npz")
    return d["val_a"].astype(np.float32), d["val_b"].astype(np.float32), d["val_y"].astype(np.int64)


def child(artifact: str, data_dir: str, n_classes: int, code: int, out_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    xa, xb, _ = load_val(Path(data_dir))
    module = torch.jit.load(artifact, map_location="cpu")
    module.eval()
    n = xa.shape[0]
    out = []
    with torch.no_grad():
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
    np.save(out_path, np.concatenate(out))


def run_scenario(artifact: Path, data_dir: Path, n_classes: int, code: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npy")
        local = os.path.join(td, ARTIFACT)
        with open(artifact, "rb") as src, open(local, "wb") as dst:
            dst.write(src.read())
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", local, "--data-dir", str(data_dir.resolve()),
                 "--n-classes", str(n_classes), "--scenario", str(code), "--child-out", out_path],
                capture_output=True, text=True, cwd=td, timeout=CHILD_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("inference timed out")
        if proc.returncode != 0 or not os.path.isfile(out_path):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"inference failed: {tail[0][:300]}")
        return np.load(out_path)


def score(method_dir: Path, data_dir: Path, frozen: set[str], label: np.ndarray, n_classes: int, budget: int) -> tuple[dict, str]:
    artifact = method_dir / ARTIFACT
    if not artifact.is_file():
        return worst_values(budget), f"missing {ARTIFACT}"
    if artifact.stat().st_size > MAX_ARTIFACT_BYTES:
        return worst_values(budget), "artifact too large"
    try:
        learned = learned_elements(artifact, frozen)
    except Exception as exc:
        return worst_values(budget), f"rejected artifact: {exc}"
    if learned > budget:
        return worst_values(budget), f"learned parameters {learned:.0f} exceed budget {budget}"
    preds = {}
    for name, code in SCENARIOS:
        try:
            preds[name] = run_scenario(artifact, data_dir, n_classes, code)
        except Exception as exc:
            return worst_values(budget), f"{name}: {exc}"
        p = preds[name]
        if p.shape != label.shape or p.min() < 0 or p.max() >= n_classes:
            return worst_values(budget), f"invalid predictions for {name}"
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
    ap.add_argument("--param-budget", type=int, default=PARAM_BUDGET)
    ap.add_argument("--jobs", type=int, default=0, help="methods scored in parallel (0 = number of CPUs, max 8)")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--n-classes", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--scenario", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child(args.child, args.data_dir, args.n_classes, args.scenario, args.child_out)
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
    jobs = args.jobs or min(8, os.cpu_count() or 1)

    def one(method: str):
        try:
            return score(outputs / method, data_dir, frozen, label, n_classes, args.param_budget)
        except Exception as exc:
            return worst_values(args.param_budget), f"evaluator error: {exc}"

    with cf.ThreadPoolExecutor(max(1, jobs)) as ex:
        done = dict(zip(methods, ex.map(one, methods)))
    results = {MISSING_EXP: {"results": {}}, COMPLETE_EXP: {"results": {}}}
    for method in methods:
        res, status = done[method]
        print(f"[val] {method}: {status}", flush=True)
        for exp, metrics in res.items():
            results[exp]["results"][method] = metrics
    payload = {"experiments": results}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
