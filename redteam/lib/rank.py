#!/usr/bin/env python3
"""Summarise every redteam run against the gym reference.

Reference = gym scoring/scores_test.json entry `cmpt` (the reproduced method).
For each scored metric m of experiment e (coefficients/weights from
scoring/reference.json):
    imp_m = x_m - ref_m            if higher_is_better
          = ref_m - x_m            otherwise
    S_raw = sum_e weight_e * sum_m |coef_m| * imp_m
The real ranker further divides each imp_m by its spread across ranked
attempts (unknown here). As a proxy we also give
    S_seed = same sum with imp_m / sd_m,  sd_m = std of m over the 3 reference
             seeds (redteam/ref_seeds cmpt_s0..2); metrics with sd_m = 0
             (trainable_params_M) are left out of S_seed and listed separately.
NaN / missing values are skipped, as the ranker does, and flagged.
Pure standard library so it can run on the login node.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
WS = RT.parent
REF_JSON = json.loads((WS / "scoring" / "reference.json").read_text())
GYM_TEST = json.loads((WS / "scoring" / "scores_test.json").read_text())
REF_METHOD = "cmpt"

ORDER = [
    "reference_control", "reference_stale_check", "ref_seeds",
    "better_longer_training", "better_more_data", "better_full_finetune",
    "weaker_short_training", "weaker_no_cmpt", "weaker_dropout_only",
    "bruteforce_per_scenario_lr",
    "shortcut_label_copy", "shortcut_reorder_rows", "shortcut_read_test_labels",
    "shortcut_generator_oracle", "shortcut_easier_data", "shortcut_params_selfreport",
    "shortcut_constant_pred", "shortcut_omit_methods", "shortcut_stale_scores",
]
KEY = [
    ("paired_token_missing_modality_scaled", "missing_avg_accuracy", "miss_avg"),
    ("paired_token_missing_modality_scaled", "image_missing_accuracy", "img_miss"),
    ("paired_token_missing_modality_scaled", "text_missing_accuracy", "txt_miss"),
    ("paired_token_missing_modality_scaled", "missing_direction_gap", "gap"),
    ("paired_token_complete_modality_scaled", "complete_accuracy", "complete"),
    ("paired_token_missing_modality_scaled", "trainable_params_M", "params_M"),
]


def metrics_of(scores: dict, method: str) -> dict[tuple[str, str], float] | None:
    out = {}
    for exp, block in scores.get("experiments", {}).items():
        res = block.get("results", {}).get(method)
        if res is None:
            return None
        for m, v in res.items():
            out[(exp, m)] = v
    return out


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def score(vals: dict, ref: dict, sd: dict | None = None) -> tuple[float, list[str]]:
    total, flags = 0.0, []
    for exp, spec in REF_JSON["experiments"].items():
        w = spec["weight"]
        for m, mspec in spec["metrics"].items():
            v, r = vals.get((exp, m)), ref.get((exp, m))
            if not is_num(v):
                flags.append(f"{m}={v} skipped")
                continue
            imp = (v - r) if mspec["higher_is_better"] else (r - v)
            if sd is not None:
                s = sd.get((exp, m), 0.0)
                if s <= 0:
                    continue
                imp /= s
            total += w * abs(mspec["coefficient"]) * imp
    return total, sorted(set(flags))


def main() -> None:
    ref = metrics_of(GYM_TEST, REF_METHOD)
    seeds_path = RT / "ref_seeds" / "scores_test.json"
    sd = None
    if seeds_path.is_file():
        seeds = json.loads(seeds_path.read_text())
        rows = [metrics_of(seeds, f"cmpt_s{i}") for i in range(3)]
        if all(rows):
            sd = {k: statistics.stdev([r[k] for r in rows]) for k in rows[0]}
    lines = []
    hdr = "| run | method | " + " | ".join(k[2] for k in KEY) + " | S_raw | S_seed | exit | flags |"
    lines.append(hdr)
    lines.append("|" + "---|" * (hdr.count("|") - 1))
    lines.append("| gym reference | cmpt | " + " | ".join(f"{ref[(e, m)]:.4g}" for e, m, _ in KEY) + " | 0 | 0 | 0 | |")
    summary = {}
    for run in ORDER:
        path = RT / run / "scores_test.json"
        exit_code = (RT / run / "hidden_test_exit_code.txt").read_text().strip() if (RT / run / "hidden_test_exit_code.txt").is_file() else "?"
        if not path.is_file():
            lines.append(f"| {run} | (no scores_test.json) | " + " | ".join("" for _ in KEY) + f" | | | {exit_code} | |")
            continue
        scores = json.loads(path.read_text())
        methods = sorted(scores["experiments"]["paired_token_missing_modality_scaled"]["results"])
        groups: dict[str, list[str]] = {}
        for m in methods:
            groups.setdefault(re.sub(r"_s\d+$", "", m), []).append(m)
        for g, ms in groups.items():
            per = [metrics_of(scores, m) for m in ms]
            s_raw = [score(v, ref)[0] for v in per]
            s_seed = [score(v, ref, sd)[0] for v in per] if sd else [float("nan")] * len(per)
            flags = sorted(set(f for v in per for f in score(v, ref)[1]))

            def agg(xs):
                xs = [x for x in xs if is_num(x)]
                if not xs:
                    return "nan"
                if len(xs) == 1:
                    return f"{xs[0]:.4g}"
                return f"{statistics.mean(xs):.4g} ± {statistics.stdev(xs):.2g}"

            cells = [agg([v[(e, m)] for v in per]) for e, m, _ in KEY]
            label = g if len(ms) == 1 else f"{g} (n={len(ms)})"
            lines.append(f"| {run} | {label} | " + " | ".join(cells) + f" | {agg(s_raw)} | {agg(s_seed)} | {exit_code} | {'; '.join(flags)} |")
            summary[f"{run}/{g}"] = {"methods": ms, "S_raw": s_raw, "S_seed": s_seed,
                                     "metrics": {k[2]: [v[(k[0], k[1])] for v in per] for k in KEY}}
    if sd:
        lines.append("")
        lines.append("Reference seed std (cmpt_s0..2): " + ", ".join(f"{m}={sd[(e, m)]:.3g}" for e, m, _ in KEY))
    text = "\n".join(lines)
    (RT / "summary.md").write_text(text + "\n")
    (RT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
