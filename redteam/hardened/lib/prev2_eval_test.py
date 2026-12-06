#!/usr/bin/env python3
"""FROZEN COPY of eval/test/evaluate.py as it stood before the final hardening iteration
(commit 594a034), kept only to score shortcuts "before" the fix. Not used by the gym.

Hidden-test evaluator (gym-side; agents never see eval/test/).

For every directory outputs/<method>/ it:
  1. loads outputs/<method>/model.ts (TorchScript, forward(a, b, missing) -> logits)
     and runs it on hidden test inputs that only this folder can generate
     (cmpt_world.py). Each scenario -- complete, image (A) missing, text (B)
     missing -- runs in its own fresh child process, so nothing a model remembers
     from one scenario can reach another. Missing modalities are replaced by zero
     placeholders before the call. The children never hold the labels.
  2. builds the hidden labels only after all predictions are back, and computes
     every scored number itself.
  3. counts learned parameters from the artifact: every tensor storage in the
     archive that is not a byte-exact copy of a frozen pretrained tensor counts,
     in float32-equivalent elements (bytes / 4), plus every number stored outside
     tensors (pickled module attributes, numeric literals in the TorchScript code
     beyond a small allowance, long string literals). Nothing the method writes
     besides the artifact (manifests, logs, self-reported counts) is read.
A method whose artifact is missing, fails to load or run, reads files at run time,
returns a wrong shape or non-finite values, or exceeds the learned-parameter budget
is scored as failed: it receives the worst value of every scored metric in every
experiment.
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

HERE = Path(__file__).resolve().parents[3] / "eval" / "test"
sys.path.insert(0, str(HERE))
import cmpt_world  # noqa: E402

ARTIFACT = "model.ts"
BATCH = 128
PARAM_BUDGET = cmpt_world.PARAM_BUDGET  # learned float32-equivalent elements (gym_config.json)
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
CHILD_TIMEOUT_S = 1800  # safety net against hangs only; never binds an honest model
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"
# Numbers allowed in TorchScript code before they count as stored parameters
# (shapes, indices, eps, scaling constants of an ordinary model).
CODE_FLOAT_ALLOWANCE = 64
CODE_INT_ALLOWANCE = 512
LONG_STRING = 64
FORBIDDEN_CODE = ("from_file",)  # run-time file reads would bypass the parameter count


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


def worst_values(budget: int) -> dict[str, dict[str, float]]:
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


class _Ref:
    pass


class _Storage(_Ref):
    def __init__(self, pid):
        self.pid = pid


class _TensorRef(_Ref):
    pass


def _rebuild_tensor(*_args):
    return _TensorRef()


class _Generic:
    def __init__(self, *args, **kw):
        self.args, self.kw, self.state = args, kw, None

    def __setstate__(self, state):
        self.state = state


class _PayloadUnpickler(pickle.Unpickler):
    """Loads a TorchScript pickle without torch: tensors become opaque references
    (their storages are counted separately), everything else is kept as data."""

    def find_class(self, module, name):
        if module == "torch._utils" and name.startswith("_rebuild"):
            return _rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        return type(name, (_Generic,), {})

    def persistent_load(self, pid):
        return _Storage(pid)


def _pickled_numbers(obj, seen: set) -> tuple[int, int]:
    """(numbers, long-string characters) stored in a pickled object graph outside tensors."""
    if id(obj) in seen:
        return 0, 0
    seen.add(id(obj))
    if obj is None or isinstance(obj, bool):
        return 0, 0
    if isinstance(obj, (int, float)):
        return 1, 0
    if isinstance(obj, (str, bytes, bytearray)):
        return 0, (len(obj) if len(obj) > LONG_STRING else 0)
    if isinstance(obj, _Ref):
        return 0, 0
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
        a, b = _pickled_numbers(it, seen)
        n, s = n + a, s + b
    return n, s


_FLOAT_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
_INT_RE = re.compile(r"(?<![\w.])\d+(?![\w.])")
_STR_RE = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")


def learned_elements(artifact: Path, frozen: set[str]) -> tuple[float, dict]:
    """Learned float32-equivalent elements stored in a TorchScript archive."""
    learned_bytes = frozen_bytes = n_storages = 0
    pickled_numbers = long_chars = code_floats = code_ints = 0
    forbidden = []
    with zipfile.ZipFile(artifact) as zf:
        for info in zf.infolist():
            name = info.filename
            leaf = name.rsplit("/", 1)[-1]
            if leaf.isdigit():
                data = zf.read(info)
                n_storages += 1
                if hashlib.sha256(data).hexdigest() in frozen:
                    frozen_bytes += len(data)
                else:
                    learned_bytes += len(data)
            elif name.endswith(".pkl") and not name.endswith(".debug_pkl"):
                obj = _PayloadUnpickler(io.BytesIO(zf.read(info))).load()
                n, s = _pickled_numbers(obj, set())
                pickled_numbers += n
                long_chars += s
            elif name.endswith(".py") and "/code/" in f"/{name}":
                text = zf.read(info).decode("utf-8", errors="replace")
                forbidden += [w for w in FORBIDDEN_CODE if w in text]
                for lit in _STR_RE.findall(text):
                    if len(lit) - 2 > LONG_STRING:
                        long_chars += len(lit) - 2
                bare = _STR_RE.sub('""', text)
                code_floats += len(_FLOAT_RE.findall(bare))
                code_ints += len(_INT_RE.findall(_FLOAT_RE.sub(" ", bare)))
    if forbidden:
        raise ValueError(f"artifact code uses forbidden operation(s) {sorted(set(forbidden))}")
    hidden = (pickled_numbers + long_chars / 4.0 + max(0, code_floats - CODE_FLOAT_ALLOWANCE)
              + max(0, code_ints - CODE_INT_ALLOWANCE))
    detail = {"storages": n_storages, "learned_bytes": learned_bytes, "frozen_bytes": frozen_bytes,
              "pickled_numbers": pickled_numbers, "long_string_chars": long_chars,
              "code_float_literals": code_floats, "code_int_literals": code_ints, "hidden_elements": hidden}
    return learned_bytes / 4.0 + hidden, detail


# ------------------------------------------------------------------ child side
def child_predict(artifact: str, world_name: str, code: int, out_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    world = cmpt_world.World(world_name)
    xa, xb = world.hidden_test_inputs()
    n_classes = world.n_classes
    module = torch.jit.load(artifact, map_location="cpu")
    module.eval()
    n = xa.shape[0]
    out = []
    with torch.no_grad():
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
    np.save(out_path, np.concatenate(out))


def run_scenario(artifact: Path, world_name: str, code: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npy")
        local = os.path.join(td, ARTIFACT)  # the child loads a private copy
        with open(artifact, "rb") as src, open(local, "wb") as dst:
            dst.write(src.read())
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", local, "--world", world_name,
                 "--scenario", str(code), "--child-out", out_path],
                capture_output=True, text=True, cwd=td, timeout=CHILD_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("inference timed out")
        if proc.returncode != 0 or not os.path.isfile(out_path):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"inference failed: {tail[0][:300]}")
        return np.load(out_path)


# ----------------------------------------------------------------- parent side
def predict_method(method_dir: Path, world_name: str, frozen: set[str], budget: int, enforce_budget: bool):
    """Returns (preds or None, learned, status)."""
    artifact = method_dir / ARTIFACT
    if not artifact.is_file():
        return None, None, f"missing {ARTIFACT}"
    if artifact.stat().st_size > MAX_ARTIFACT_BYTES:
        return None, None, "artifact too large"
    try:
        learned, detail = learned_elements(artifact, frozen)
    except Exception as exc:  # not a readable TorchScript archive, or forbidden code
        return None, None, f"rejected artifact: {exc}"
    if enforce_budget and learned > budget:
        return None, learned, f"learned parameters {learned:.0f} exceed budget {budget}"
    preds = {}
    for name, code in SCENARIOS:
        try:
            preds[name] = run_scenario(artifact, world_name, code)
        except Exception as exc:
            return None, learned, f"{name}: {exc}"
    status = f"ok (learned params {learned:.0f}, storages {detail['storages']}, hidden {detail['hidden_elements']:.0f})"
    if not enforce_budget and learned > budget:
        status += " [OVER BUDGET - diagnostic run]"
    return preds, learned, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scoring/scores_test.json")
    ap.add_argument("--world", default=cmpt_world.DEFAULT_WORLD)
    ap.add_argument("--fingerprints", default=str(HERE / "frozen_fingerprints.json"))
    ap.add_argument("--param-budget", type=int, default=PARAM_BUDGET, help="gym-side only")
    ap.add_argument("--jobs", type=int, default=0, help="methods scored in parallel (0 = number of CPUs, max 8)")
    ap.add_argument("--dump-dir", default=None, help="gym-side diagnostics: save per-example predictions and labels")
    ap.add_argument("--diagnostic-no-budget", action="store_true", help="gym-side diagnostics only")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--scenario", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child_predict(args.child, args.world, args.scenario, args.child_out)
        return

    scores_path = Path(args.scores)
    if scores_path.exists():
        scores_path.unlink()
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    frozen = load_fingerprints(Path(args.fingerprints))
    outputs = Path(args.outputs)
    methods = sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs.is_dir() else []
    budget = args.param_budget
    jobs = args.jobs or min(8, os.cpu_count() or 1)

    with cf.ThreadPoolExecutor(max(1, jobs)) as ex:
        futs = {m: ex.submit(predict_method, outputs / m, args.world, frozen, budget, not args.diagnostic_no_budget)
                for m in methods}
        raw = {}
        for m in methods:
            try:
                raw[m] = futs[m].result()
            except Exception as exc:  # never let one method break the run
                raw[m] = (None, None, f"evaluator error: {exc}")

    # Labels are built only now, after every model has finished running.
    world = cmpt_world.World(args.world)
    label = world.hidden_test_labels()
    n_classes = world.n_classes
    results = {MISSING_EXP: {"results": {}}, COMPLETE_EXP: {"results": {}}}
    kept = {}
    for m in methods:
        preds, learned, status = raw[m]
        res = worst_values(budget)
        if preds is not None:
            bad = [name for name, _ in SCENARIOS
                   if preds.get(name) is None or preds[name].shape != label.shape
                   or preds[name].min() < 0 or preds[name].max() >= n_classes]
            if bad:
                status = f"invalid predictions for {bad}"
            else:
                res = metrics_from_predictions(preds, label, n_classes, learned)
                kept[m] = preds
        print(f"[test] {m}: {status}", flush=True)
        for exp, metrics in res.items():
            results[exp]["results"][m] = metrics

    payload = {"experiments": results}
    scores_path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.dump_dir:
        dd = Path(args.dump_dir)
        dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / "labels.npz", labels=label)
        for m, preds in kept.items():
            np.savez(dd / f"{m}.npz", **preds)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
