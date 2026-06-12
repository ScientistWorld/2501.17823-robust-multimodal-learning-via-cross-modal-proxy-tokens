#!/usr/bin/env python3
"""Generate a small paired-modality classification benchmark for CMPT.

The original paper evaluates on large public multimodal datasets. This
deterministic substitute keeps the same missing-modality structure: each sample
has two tokenized modalities and a class label; evaluation masks modalities at
test time.

Labels are a Cartesian product of two latent factors. Modality A directly
encodes factor A and carries a weaker shadow of factor B; modality B mirrors
that structure. A complete-input classifier can solve the task by adding the
two direct factors. When one modality is absent, the no-proxy model lacks the
direct factor it trained against, while CMPT can use the weak shadow to learn a
proxy for the missing CLS representation through the paper's alignment loss.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _make_split(
    rng: np.random.Generator,
    direct_a: np.ndarray,
    direct_b: np.ndarray,
    shadow_a_from_b: np.ndarray,
    shadow_b_from_a: np.ndarray,
    n_samples: int,
    n_tokens: int,
    noise: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_factors, dim = direct_a.shape
    n_classes = n_factors * n_factors
    labels = rng.integers(0, n_classes, size=n_samples, dtype=np.int64)
    factor_a = labels // n_factors
    factor_b = labels % n_factors

    token_bias_a = rng.normal(0.0, 0.08, size=(n_tokens, dim)).astype(np.float32)
    token_bias_b = rng.normal(0.0, 0.08, size=(n_tokens, dim)).astype(np.float32)

    # Put the direct and shadow evidence on alternating token positions. This
    # gives the transformer a non-trivial token-selection problem while keeping
    # the proxy signal recoverable at this scale.
    direct_mask = np.zeros((n_tokens, 1), dtype=np.float32)
    direct_mask[::2] = 1.0
    shadow_mask = 1.0 - direct_mask
    mod_a = direct_mask[None, :, :] * direct_a[factor_a, None, :]
    mod_a += shadow_mask[None, :, :] * shadow_a_from_b[factor_b, None, :]
    mod_b = direct_mask[None, :, :] * direct_b[factor_b, None, :]
    mod_b += shadow_mask[None, :, :] * shadow_b_from_a[factor_a, None, :]
    mod_a += token_bias_a[None, :, :]
    mod_b += token_bias_b[None, :, :]
    mod_a += rng.normal(0.0, noise, size=mod_a.shape).astype(np.float32)
    mod_b += rng.normal(0.0, noise, size=mod_b.shape).astype(np.float32)
    return mod_a.astype(np.float32), mod_b.astype(np.float32), labels


def generate(output: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_factors = 4
    n_classes = n_factors * n_factors
    dim = 32
    n_tokens = 12

    # Orthogonal-ish factor codes reduce accidental single-modality class
    # separability while leaving a recoverable cross-modal shadow for CMPT.
    base_a = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_b = rng.normal(0.0, 1.0, size=(n_factors, dim)).astype(np.float32)
    base_a /= np.linalg.norm(base_a, axis=1, keepdims=True)
    base_b /= np.linalg.norm(base_b, axis=1, keepdims=True)
    direct_a = (2.6 * base_a).astype(np.float32)
    direct_b = (2.6 * base_b).astype(np.float32)
    shadow_a_from_b = (1.15 * base_b).astype(np.float32)
    shadow_b_from_a = (1.15 * base_a).astype(np.float32)

    arrays: dict[str, np.ndarray] = {
        "n_classes": np.array(n_classes, dtype=np.int64),
        "feature_dim": np.array(dim, dtype=np.int64),
    }
    for split, n in [("train", 3200), ("val", 640), ("test", 960)]:
        a, b, y = _make_split(
            rng,
            direct_a,
            direct_b,
            shadow_a_from_b,
            shadow_b_from_a,
            n,
            n_tokens,
            noise=0.95,
        )
        arrays[f"{split}_a"] = a
        arrays[f"{split}_b"] = b
        arrays[f"{split}_y"] = y

    np.savez_compressed(output, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/cmpt_synthetic.npz")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    generate(Path(args.output), args.seed)


if __name__ == "__main__":
    main()
