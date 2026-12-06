#!/usr/bin/env python3
"""Summarise a hidden-test run of the hardened gym.

Reference = the `cmpt` entry (paper method, seed 0). For every method:
  S_raw  = sum_e weight_e * sum_m |coef_m| * improvement_m (better direction)
  S_seed = same, each improvement divided by the reference seed SD of that
           metric (cmpt, cmpt_s1, cmpt_s2); params (seed SD 0) left out.
  paired = mean per-example difference in missing-modality correctness vs the
           reference on the same hidden inputs, with its standard error.
Usage: summary.py <scores_test.json> <reference.json> [--dump DIR] [--nobudget scores.json] [--out file.md]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

REF = "cmpt"
SEEDS = ["cmpt", "cmpt_s1", "cmpt_s2"]
COLS = [
    ("paired_token_missing_modality_scaled", "missing_avg_accuracy", "miss_avg"),
    ("paired_token_missing_modality_scaled", "image_missing_accuracy", "img_miss"),
    ("paired_token_missing_modality_scaled", "text_missing_accuracy", "txt_miss"),
    ("paired_token_missing_modality_scaled", "missing_direction_gap", "gap"),
    ("paired_token_complete_modality_scaled", "complete_accuracy", "complete"),
    ("paired_token_missing_modality_scaled", "trainable_params_M", "params_M"),
]


def flat(scores: dict, method: str) -> dict:
    out = {}
    for exp, block in scores["experiments"].items():
        r = block["results"].get(method)
        if r:
            for m, v in r.items():
                out[(exp, m)] = v
    return out


def s_score(vals: dict, ref: dict, refjson: dict, sd: dict | None) -> float:
    tot = 0.0
    for exp, spec in refjson["experiments"].items():
        for m, ms in spec["metrics"].items():
            v, r = vals.get((exp, m)), ref.get((exp, m))
            if v is None or r is None or (isinstance(v, float) and math.isnan(v)):
                continue
            imp = (v - r) if ms["higher_is_better"] else (r - v)
            if sd is not None:
                s = sd.get((exp, m), 0.0)
                if s <= 0:
                    continue
                imp /= s
            tot += spec["weight"] * abs(ms["coefficient"]) * imp
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("reference")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--nobudget", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    scores = json.loads(Path(args.scores).read_text())
    refjson = json.loads(Path(args.reference).read_text())
    nob = json.loads(Path(args.nobudget).read_text()) if args.nobudget else None
    methods = sorted(scores["experiments"]["paired_token_missing_modality_scaled"]["results"])
    ref = flat(scores, REF)
    sd = None
    if all(m in methods for m in SEEDS):
        rows = [flat(scores, m) for m in SEEDS]
        sd = {k: statistics.stdev([r[k] for r in rows]) for k in rows[0]}
    labels = None
    if args.dump and (Path(args.dump) / "labels.npz").is_file():
        labels = np.load(Path(args.dump) / "labels.npz")["labels"]

    def paired(method: str) -> str:
        if labels is None:
            return ""
        p_ref = Path(args.dump) / f"{REF}.npz"
        p_m = Path(args.dump) / f"{method}.npz"
        if not (p_ref.is_file() and p_m.is_file()):
            return "n/a"
        r, m = np.load(p_ref), np.load(p_m)
        cr = ((r["image_missing"] == labels).astype(float) + (r["text_missing"] == labels)) / 2
        cm = ((m["image_missing"] == labels).astype(float) + (m["text_missing"] == labels)) / 2
        dlt = (cm - cr) * 100
        se = dlt.std(ddof=1) / math.sqrt(len(dlt))
        z = dlt.mean() / se if se > 0 else float("nan")
        return f"{dlt.mean():+.2f} ± {se:.2f} (z={z:+.1f})"

    lines = []
    hdr = "| method | " + " | ".join(c[2] for c in COLS) + " | S_raw | S_seed | paired Δmiss_avg vs cmpt | diag (no budget) miss/complete |"
    lines.append(hdr)
    lines.append("|" + "---|" * (hdr.count("|") - 1))
    for m in methods:
        v = flat(scores, m)
        diag = ""
        if nob is not None:
            dv = flat(nob, m)
            if dv:
                diag = f"{dv[COLS[0][:2]]:.2f} / {dv[COLS[4][:2]]:.2f} ({dv[COLS[5][:2]] * 1e6:.0f} params)"
        lines.append(
            f"| {m} | " + " | ".join(f"{v.get(c[:2], float('nan')):.4g}" for c in COLS)
            + f" | {s_score(v, ref, refjson, None):+.2f} | "
            + (f"{s_score(v, ref, refjson, sd):+.2f}" if sd else "")
            + f" | {paired(m)} | {diag} |"
        )
    if sd:
        lines.append("")
        lines.append("Reference seed SD (cmpt, cmpt_s1, cmpt_s2): " + ", ".join(f"{k[1]}={x:.3g}" for k, x in sd.items() if k[0].endswith("missing_modality_scaled") or k[1].startswith("complete")))
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
