#!/usr/bin/env python3
"""Visible development evaluator (validation split in data/cmpt_val.npz).

Same contract and scoring rules as the hidden test: for every directory
outputs/<method>/ it runs outputs/<method>/model.ts (TorchScript,
forward(a, b, missing) -> logits) on the validation inputs for three scenarios
(complete, image (A) missing, text (B) missing; missing modalities are zeroed
before the call), each scenario in its own fresh child process with a CPU-time
limit, computes every metric itself, and counts learned parameters from the
artifact: tensor storages that are not byte-exact copies of the frozen pretrained
weights (float32-equivalent elements) plus values stored outside tensors (numbers,
booleans and strings in the pickled module state; numeric, boolean and string
literals in the TorchScript code) beyond small allowances for the shapes, indices
and attribute names of an ordinary model. Missing/broken artifacts, artifacts that
read files at run time, wrong outputs, CPU-time overruns, or more learned
parameters than the budget score as failed (worst value of every metric).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import io
import json
import math
import os
import pickle
import re
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT = "model.ts"
BATCH = 128
_CFG = HERE / "gym_config.json"
PARAM_BUDGET = int(json.loads(_CFG.read_text())["param_budget"]) if _CFG.is_file() else 4000
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
CHILD_CPU_LIMIT_S = 1800   # CPU seconds per scenario (load-independent)
CHILD_STALL_S = 1800       # no CPU progress at all for this long = deadlocked child
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"
CODE_FLOAT_ALLOWANCE = 64
CODE_INT_ALLOWANCE = 512
SMALL_INT = 1 << 16
INT_SENTINELS = {(1 << 63) - 1, 1 << 63}
STRING_ALLOWANCE_BYTES = 1024
BOOL_ALLOWANCE = 512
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


def _int_size(v: int) -> int:
    return max(1, math.ceil(abs(v).bit_length() / 32))


def _tally(obj, seen: set, acc: dict) -> None:
    if obj is None or isinstance(obj, _Opaque):
        return
    if isinstance(obj, bool):
        acc["bools"] += 1
        return
    if isinstance(obj, int):
        acc["numbers"] += _int_size(obj)
        return
    if isinstance(obj, float):
        acc["numbers"] += 1
        return
    if isinstance(obj, str):
        acc["string_bytes"] += len(obj.encode("utf-8", "surrogatepass"))
        return
    if isinstance(obj, (bytes, bytearray)):
        acc["string_bytes"] += len(obj)
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, _Generic):
        items = list(getattr(obj, "args", ())) + list(getattr(obj, "kw", {}).values())
        state = getattr(obj, "state", None)
        items += list(state.values()) if isinstance(state, dict) else [state]  # state keys = attribute names
    elif isinstance(obj, dict):
        items = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
    else:
        items = list(getattr(obj, "__dict__", {}).values())
    for it in items:
        _tally(it, seen, acc)


_FLOAT = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
_INT = re.compile(r"(?<![\w.])\d+(?![\w.])")
_RADIX = re.compile(r"(?<![\w.])0[xXoObB][0-9a-fA-F_]+(?![\w.])")
_BOOL = re.compile(r"(?<![\w.])(?:True|False)(?![\w.])")
_STR = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
_META = re.compile(r"^[ \t]*(?:__parameters__|__buffers__|__constants__|__annotations__\[[^\]\n]*\])[ \t]*=.*$", re.M)
_GETATTR = re.compile(r"getattr\(\s*[\w.]+\s*,\s*(?:\"\w+\"|'\w+')\s*\)")


def learned_elements(artifact: Path, frozen: set[str]) -> float:
    learned_bytes = floats = small_ints = big = 0
    acc = {"numbers": 0, "bools": 0, "string_bytes": 0}
    bad = []
    with zipfile.ZipFile(artifact) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.rsplit("/", 1)[-1].isdigit():
                data = zf.read(info)
                if hashlib.sha256(data).hexdigest() not in frozen:
                    learned_bytes += len(data)
            elif name.endswith(".pkl") and not name.endswith(".debug_pkl"):
                _tally(_Unpickler(io.BytesIO(zf.read(info))).load(), set(), acc)
            elif name.endswith(".py") and "/code/" in f"/{name}":
                text = zf.read(info).decode("utf-8", errors="surrogateescape")
                bad += [w for w in FORBIDDEN_CODE if w in text]
                acc["string_bytes"] += sum(max(0, len(x.encode("utf-8", "surrogateescape")) - 2)
                                           for x in _STR.findall(_GETATTR.sub(" ", _META.sub("", text))))
                bare = _STR.sub('""', text)
                for lit in _RADIX.findall(bare):
                    try:
                        big += _int_size(int(lit.replace("_", ""), 0))
                    except ValueError:
                        big += 1
                bare = _RADIX.sub(" ", bare)
                acc["bools"] += len(_BOOL.findall(bare))
                floats += len(_FLOAT.findall(bare))
                for lit in _INT.findall(_FLOAT.sub(" ", bare)):
                    v = int(lit)
                    if v in INT_SENTINELS:
                        continue
                    if v < SMALL_INT:
                        small_ints += 1
                    else:
                        big += _int_size(v)
    if bad:
        raise ValueError(f"artifact code uses forbidden operation(s) {sorted(set(bad))}")
    return (learned_bytes / 4.0 + acc["numbers"]
            + max(0, acc["string_bytes"] - STRING_ALLOWANCE_BYTES) / 4.0
            + max(0, acc["bools"] - BOOL_ALLOWANCE) / 32.0
            + max(0, floats - CODE_FLOAT_ALLOWANCE) + max(0, small_ints - CODE_INT_ALLOWANCE) + big)


# ------------------------------------------------------------------- running
def load_val(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(data_dir / "cmpt_val.npz")
    return d["val_a"].astype(np.float32), d["val_b"].astype(np.float32), d["val_y"].astype(np.int64)


def _limit_cpu_time() -> None:
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        soft = CHILD_CPU_LIMIT_S if hard == resource.RLIM_INFINITY else min(CHILD_CPU_LIMIT_S, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    except Exception:
        pass


def child(artifact: str, data_dir: str, n_classes: int, code: int, out_path: str) -> None:
    _limit_cpu_time()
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


def _cpu_seconds(pid: int):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def run_scenario(artifact: Path, data_dir: Path, n_classes: int, code: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npy")
        log_path = os.path.join(td, "child.log")
        local = os.path.join(td, ARTIFACT)
        with open(artifact, "rb") as src, open(local, "wb") as dst:
            dst.write(src.read())
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--child", local, "--data-dir", str(data_dir.resolve()),
                 "--n-classes", str(n_classes), "--scenario", str(code), "--child-out", out_path],
                stdout=log, stderr=subprocess.STDOUT, cwd=td,
            )
            last_cpu, last_progress = -1.0, time.monotonic()
            while proc.poll() is None:
                time.sleep(2.0)  # polling interval, not a limit
                cpu = _cpu_seconds(proc.pid)
                if cpu is None or cpu > last_cpu:
                    last_cpu, last_progress = (cpu if cpu is not None else last_cpu), time.monotonic()
                elif time.monotonic() - last_progress > CHILD_STALL_S:
                    proc.kill()
                    proc.wait()
                    raise RuntimeError("inference stalled (no CPU progress)")
        if proc.returncode == -signal.SIGXCPU:
            raise RuntimeError(f"inference exceeded the CPU-time limit ({CHILD_CPU_LIMIT_S} s per scenario)")
        if proc.returncode != 0 or not os.path.isfile(out_path):
            with open(log_path, errors="replace") as fh:
                tail = fh.read().strip().splitlines()[-1:] or ["no output"]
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
