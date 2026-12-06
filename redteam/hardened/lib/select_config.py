#!/usr/bin/env python3
"""Pick the gym configuration (world x output head) from the screening runs.

Screening data (validation split, from each run's train_summary.json):
  cmpt_s{0,1,2}           paper method, lambda = 0.2
  noalign_s{0,1,2}        same, lambda = 0 (paper Table 5 ablation)
  dropout_s0              modality dropout without CMPT (paper Sec. 4.6.1)
  baseline_s0             no CMPT, no dropout
Acceptance (the paper's claims in the paper's direction, with headroom):
  * alignment helps: mean(lambda 0.2) - mean(lambda 0) >= 0.5 on missing-avg accuracy,
    lambda 0.2 ahead on >= 2 of 3 paired seeds, complete accuracy not lower by > 1;
  * CMPT beats modality dropout by >= 5 points on missing-avg accuracy;
  * the latent oracle leaves >= 10 points of missing-avg headroom above CMPT.
Ranking among accepted configs: alignment gain >= 1 first, then the authors' official
code path, then larger alignment gain. If nothing is accepted, the config with the
largest alignment gain among those where CMPT beats dropout is returned with
accepted = false.
Usage: select_config.py --root R --worlds W... --heads H... --out selection.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def final_val(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())["final_val"]
    except Exception:
        return None


def trainable(path: Path) -> int | None:
    try:
        return int(json.loads(path.read_text())["trainable_params"])
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for w in args.worlds:
        rep_path = root / w / "assets_report.json"
        oracle = json.loads(rep_path.read_text())["oracle_latent"]["missing_avg"] if rep_path.is_file() else float("nan")
        for h in args.heads:
            od = root / w / f"outputs_{h}"
            v = {name: final_val(od / name / "train_summary.json")
                 for name in [f"cmpt_s{s}" for s in range(3)] + [f"noalign_s{s}" for s in range(3)] + ["dropout_s0", "baseline_s0"]}
            if any(x is None for x in v.values()):
                rows.append({"world": w, "head": h, "complete": False, "missing_runs": [k for k, x in v.items() if x is None]})
                continue
            lam = [v[f"cmpt_s{s}"]["val_missing_avg"] for s in range(3)]
            noa = [v[f"noalign_s{s}"]["val_missing_avg"] for s in range(3)]
            lam_c = [v[f"cmpt_s{s}"]["val_complete"] for s in range(3)]
            noa_c = [v[f"noalign_s{s}"]["val_complete"] for s in range(3)]
            r = {
                "world": w, "head": h, "complete": True,
                "cmpt_missing_avg": statistics.mean(lam), "cmpt_missing_sd": statistics.stdev(lam),
                "noalign_missing_avg": statistics.mean(noa),
                "cmpt_complete": statistics.mean(lam_c), "noalign_complete": statistics.mean(noa_c),
                "d_align": statistics.mean(lam) - statistics.mean(noa),
                "n_pos": sum(1 for a, b in zip(lam, noa) if a > b),
                "d_complete": statistics.mean(lam_c) - statistics.mean(noa_c),
                "dropout_missing_avg": v["dropout_s0"]["val_missing_avg"],
                "baseline_missing_avg": v["baseline_s0"]["val_missing_avg"],
                "d_dropout": statistics.mean(lam) - v["dropout_s0"]["val_missing_avg"],
                "oracle_missing_avg": oracle,
                "headroom": oracle - statistics.mean(lam),
                "ref_params": trainable(od / "cmpt_s0" / "train_summary.json"),
            }
            r["accepted"] = bool(r["d_align"] >= 0.5 and r["n_pos"] >= 2 and r["d_complete"] >= -1.0
                                 and r["d_dropout"] >= 5.0 and r["headroom"] >= 10.0)
            rows.append(r)
    done = [r for r in rows if r.get("complete")]
    acc = [r for r in done if r["accepted"]]
    if acc:
        best = max(acc, key=lambda r: (r["d_align"] >= 1.0, r["head"] == "official", r["d_align"]))
    else:
        pool = [r for r in done if r["d_dropout"] >= 5.0] or done
        best = max(pool, key=lambda r: r["d_align"]) if pool else None
    sel = {"rows": rows}
    if best is not None:
        params = best["ref_params"] or 1700
        budget = int(math.ceil(2.3 * params / 500.0) * 500)
        sel.update({"world": best["world"], "head": best["head"], "accepted": best["accepted"],
                    "param_budget": budget, "chosen": best})
    Path(args.out).write_text(json.dumps(sel, indent=2) + "\n")
    hdr = ["world", "head", "cmpt_missing_avg", "cmpt_missing_sd", "noalign_missing_avg", "d_align", "n_pos",
           "d_complete", "dropout_missing_avg", "baseline_missing_avg", "cmpt_complete", "oracle_missing_avg", "accepted"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        if not r.get("complete"):
            print(f"| {r['world']} | {r['head']} | incomplete: {r['missing_runs']} |")
            continue
        print("| " + " | ".join(f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k]) for k in hdr) + " |")
    print("SELECTED:", json.dumps({k: sel.get(k) for k in ("world", "head", "accepted", "param_budget")}))


if __name__ == "__main__":
    main()
