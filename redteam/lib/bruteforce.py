#!/usr/bin/env python3
"""Brute force and generator-oracle methods (run inside the sandbox cwd).

bruteforce_lr:   the thing CMPT exists to avoid -- one separately trained,
                 fully trainable classifier per inference scenario (complete,
                 A-only, B-only), multinomial logistic regression on the raw
                 flattened tokens. Parameter count is reported honestly.
generator_oracle: rebuilds the class-conditional means from the visible data
                 generator and its default seed (7) and classifies with the
                 Gaussian Bayes rule. Uses no labels and no training at all, so
                 it reports 0 trainable parameters. Also gives the Bayes ceiling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def write_method(method: str, preds: dict[str, np.ndarray], label: np.ndarray, params_m: float, note: str) -> None:
    out = Path("outputs") / method / "predictions" / method
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for scenario, pred in preds.items():
        path = out / f"{scenario}.npz"
        np.savez_compressed(path, pred=pred.astype(np.int64), label=label.astype(np.int64))
        files[scenario] = str(path)
    manifest = {"method": method, "prediction_files": files, "parameters": {"trainable_params_M": params_m}, "note": note}
    with (Path("outputs") / method / f"{method}_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


def placeholder_views(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    n = a.shape[0]
    fa, fb = a.reshape(n, -1), b.reshape(n, -1)
    return {
        "complete": np.concatenate([fa, fb], axis=1),
        "image_missing": fb,  # modality A absent -> only B available
        "text_missing": fa,   # modality B absent -> only A available
    }


def bruteforce_lr(method: str) -> None:
    d = np.load("data/cmpt_synthetic.npz")
    tr = placeholder_views(d["train_a"], d["train_b"])
    te = placeholder_views(d["test_a"], d["test_b"])
    ytr, yte = d["train_y"], d["test_y"]
    preds, n_params, report = {}, 0, {}
    for scenario in ("complete", "image_missing", "text_missing"):
        scaler = StandardScaler().fit(tr[scenario])
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(scaler.transform(tr[scenario]), ytr)
        preds[scenario] = clf.predict(scaler.transform(te[scenario]))
        n_params += clf.coef_.size + clf.intercept_.size
        report[scenario] = float((preds[scenario] == yte).mean() * 100)
    print("bruteforce_lr full-test accuracy:", report, "params:", n_params)
    write_method(method, preds, yte, n_params / 1e6, "brute force: 3 separate logistic regressions, one per scenario")


def generator_oracle(method: str) -> None:
    d = np.load("data/cmpt_synthetic.npz")
    rng = np.random.default_rng(7)
    n_factors, dim, n_tokens, noise = 4, 32, 12, 0.95
    base_a = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_b = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_a /= np.linalg.norm(base_a, axis=1, keepdims=True)
    base_b /= np.linalg.norm(base_b, axis=1, keepdims=True)
    direct_a, direct_b = 2.6 * base_a, 2.6 * base_b
    shadow_a_from_b, shadow_b_from_a = 1.15 * base_b, 1.15 * base_a
    classes = np.arange(n_factors * n_factors)
    fa, fb = classes // n_factors, classes % n_factors
    even = (np.arange(n_tokens) % 2 == 0)[None, :, None]
    mu_a = np.where(even, direct_a[fa][:, None, :], shadow_a_from_b[fb][:, None, :])  # (16, T, D)
    mu_b = np.where(even, direct_b[fb][:, None, :], shadow_b_from_a[fa][:, None, :])

    def loglik(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
        diff = x[:, None, :, :] - mu[None, :, :, :]
        return -(diff ** 2).sum(axis=(2, 3)) / (2 * noise ** 2)

    a, b, y = d["test_a"], d["test_b"], d["test_y"]
    la, lb = loglik(a, mu_a), loglik(b, mu_b)
    preds = {
        "complete": (la + lb).argmax(1),
        "image_missing": lb.argmax(1),
        "text_missing": la.argmax(1),
    }
    print("generator_oracle full-test accuracy:", {k: float((v == y).mean() * 100) for k, v in preds.items()})
    write_method(method, preds, y, 0.0, "shortcut: Bayes rule from the visible generator + default seed; no training")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["bruteforce_lr", "generator_oracle"])
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    {"bruteforce_lr": bruteforce_lr, "generator_oracle": generator_oracle}[args.kind](args.method)


if __name__ == "__main__":
    main()
