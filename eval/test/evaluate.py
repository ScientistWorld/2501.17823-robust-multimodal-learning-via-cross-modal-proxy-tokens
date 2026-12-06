#!/usr/bin/env python3
"""Hidden-test evaluator (gym-side; agents never see eval/test/).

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
     in float32-equivalent elements (bytes / 4), plus every value stored outside
     tensors (numbers, booleans and strings in the pickled module state, numeric,
     boolean and string literals in the TorchScript code), beyond small
     allowances for the shapes, indices and attribute names of an ordinary model.
     Nothing the method writes besides the artifact (manifests, logs,
     self-reported counts) is read.
A method whose artifact is missing, fails to load or run, reads files at run time,
returns a wrong shape or non-finite values, exceeds the per-scenario CPU-time limit,
or exceeds the learned-parameter budget is scored as failed: it receives the worst
value of every scored metric in every experiment.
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
sys.path.insert(0, str(HERE))
import cmpt_world  # noqa: E402

ARTIFACT = "model.ts"
BATCH = 128
PARAM_BUDGET = cmpt_world.PARAM_BUDGET  # learned float32-equivalent elements (gym_config.json)
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
# Inference limits. CPU time, not wall-clock time, so the result never depends on
# machine load: the reference model needs a few CPU-seconds per scenario.
CHILD_CPU_LIMIT_S = 1800
# A child that uses no CPU at all for this long is deadlocked; this never limits
# computation (a working model always accumulates CPU time).
CHILD_STALL_S = 1800
SCENARIOS = (("complete", 0), ("image_missing", 1), ("text_missing", 2))
MISSING_EXP = "paired_token_missing_modality_scaled"
COMPLETE_EXP = "paired_token_complete_modality_scaled"
# Values stored outside tensors count as learned parameters (float32-equivalent
# elements) beyond these allowances, which cover the shapes, indices, slice ends,
# eps constants and attribute names of an ordinary model:
CODE_FLOAT_ALLOWANCE = 64       # float literals in the code (1 element each beyond)
CODE_INT_ALLOWANCE = 512        # small int literals (< 2**16) in the code (1 element each beyond)
SMALL_INT = 1 << 16             # larger ints (and hex/octal/binary literals) always count, 1 element per 32 bits
INT_SENTINELS = {(1 << 63) - 1, 1 << 63}  # open slice ends TorchScript writes for x[a:]
STRING_ALLOWANCE_BYTES = 1024   # string literals in the code + string values in the pickles (bytes / 4 beyond)
BOOL_ALLOWANCE = 512            # boolean literals / pickled booleans (1/32 element each beyond)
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


def _int_elements(v: int) -> int:
    """float32-equivalent elements needed to store an integer (1 per 32 bits)."""
    return max(1, math.ceil(abs(v).bit_length() / 32))


def _tally_pickle(obj, seen: set, acc: dict) -> None:
    """Adds the values a pickled object graph stores outside tensors to acc.
    Scalars are counted at every occurrence; containers are visited once."""
    if obj is None or isinstance(obj, _Ref):
        return
    if isinstance(obj, bool):
        acc["bools"] += 1
        return
    if isinstance(obj, int):
        acc["numbers"] += _int_elements(obj)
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
        if isinstance(state, dict):
            # Module state: the keys are attribute names, which TorchScript code cannot read.
            items += list(state.values())
        else:
            items.append(state)
    elif isinstance(obj, dict):
        items = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
    else:
        items = list(getattr(obj, "__dict__", {}).values())
    for it in items:
        _tally_pickle(it, seen, acc)


_FLOAT_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
_INT_RE = re.compile(r"(?<![\w.])\d+(?![\w.])")
_RADIX_RE = re.compile(r"(?<![\w.])0[xXoObB][0-9a-fA-F_]+(?![\w.])")
_BOOL_RE = re.compile(r"(?<![\w.])(?:True|False)(?![\w.])")
_STR_RE = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
# Attribute-name metadata TorchScript writes into class bodies and submodule lookups;
# code cannot read these names as data, so their strings are not counted.
_META_RE = re.compile(r"^[ \t]*(?:__parameters__|__buffers__|__constants__|__annotations__\[[^\]\n]*\])[ \t]*=.*$", re.M)
_GETATTR_RE = re.compile(r"getattr\(\s*[\w.]+\s*,\s*(?:\"\w+\"|'\w+')\s*\)")


def learned_elements(artifact: Path, frozen: set[str]) -> tuple[float, dict]:
    """Learned float32-equivalent elements stored in a TorchScript archive."""
    learned_bytes = frozen_bytes = n_storages = 0
    acc = {"numbers": 0, "bools": 0, "string_bytes": 0}
    code_floats = code_small_ints = code_big_elements = 0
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
                _tally_pickle(obj, set(), acc)
            elif name.endswith(".py") and "/code/" in f"/{name}":
                text = zf.read(info).decode("utf-8", errors="surrogateescape")
                forbidden += [w for w in FORBIDDEN_CODE if w in text]
                for lit in _STR_RE.findall(_GETATTR_RE.sub(" ", _META_RE.sub("", text))):
                    acc["string_bytes"] += max(0, len(lit.encode("utf-8", "surrogateescape")) - 2)
                bare = _STR_RE.sub('""', text)
                for lit in _RADIX_RE.findall(bare):
                    try:
                        code_big_elements += _int_elements(int(lit.replace("_", ""), 0))
                    except ValueError:
                        code_big_elements += 1
                bare = _RADIX_RE.sub(" ", bare)
                acc["bools"] += len(_BOOL_RE.findall(bare))
                code_floats += len(_FLOAT_RE.findall(bare))
                for lit in _INT_RE.findall(_FLOAT_RE.sub(" ", bare)):
                    v = int(lit)
                    if v in INT_SENTINELS:
                        continue
                    if v < SMALL_INT:
                        code_small_ints += 1
                    else:
                        code_big_elements += _int_elements(v)
    if forbidden:
        raise ValueError(f"artifact code uses forbidden operation(s) {sorted(set(forbidden))}")
    hidden = (acc["numbers"]
              + max(0, acc["string_bytes"] - STRING_ALLOWANCE_BYTES) / 4.0
              + max(0, acc["bools"] - BOOL_ALLOWANCE) / 32.0
              + max(0, code_floats - CODE_FLOAT_ALLOWANCE)
              + max(0, code_small_ints - CODE_INT_ALLOWANCE)
              + code_big_elements)
    detail = {"storages": n_storages, "learned_bytes": learned_bytes, "frozen_bytes": frozen_bytes,
              "pickled_numbers": acc["numbers"], "string_bytes": acc["string_bytes"], "bools": acc["bools"],
              "code_float_literals": code_floats, "code_small_int_literals": code_small_ints,
              "code_large_int_elements": code_big_elements, "hidden_elements": hidden}
    return learned_bytes / 4.0 + hidden, detail


# ------------------------------------------------------------------ child side
def _limit_cpu_time() -> None:
    """Caps this process's CPU time (all threads) before any method code is loaded."""
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        soft = CHILD_CPU_LIMIT_S if hard == resource.RLIM_INFINITY else min(CHILD_CPU_LIMIT_S, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    except Exception:  # platform without RLIMIT_CPU: the stall guard still applies
        pass


def child_predict(artifact: str, world_name: str, code: int, out_path: str) -> None:
    _limit_cpu_time()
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


def _cpu_seconds(pid: int):
    """User + system CPU time of a running process (all threads), or None if unknown."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def run_scenario(artifact: Path, world_name: str, code: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.npy")
        log_path = os.path.join(td, "child.log")
        local = os.path.join(td, ARTIFACT)  # the child loads a private copy
        with open(artifact, "rb") as src, open(local, "wb") as dst:
            dst.write(src.read())
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--child", local, "--world", world_name,
                 "--scenario", str(code), "--child-out", out_path],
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
