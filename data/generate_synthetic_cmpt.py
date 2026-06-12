#!/usr/bin/env python3
"""Generate a small paired-modality classification benchmark for CMPT.

The original paper evaluates on large public multimodal datasets. This
deterministic substitute keeps the same problem structure: each sample has two
tokenized modalities and a class label; evaluation masks modalities at test
time. The data are intentionally noisy enough that the no-proxy baseline loses
substantial accuracy when a modality is absent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _make_split(
    rng: np.random.Generator,
    prototypes_a: np.ndarray,
    prototypes_b: np.ndarray,
    n_samples: int,
    n_tokens: int,
    noise: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_classes, dim = prototypes_a.shape
    labels = rng.integers(0, n_classes, size=n_samples, dtype=np.int64)
    token_bias_a = rng.normal(0.0, 0.15, size=(n_tokens, dim)).astype(np.float32)
    token_bias_b = rng.normal(0.0, 0.15, size=(n_tokens, dim)).astype(np.float32)

    mod_a = prototypes_a[labels, None, :] + token_bias_a[None, :, :]
    mod_b = prototypes_b[labels, None, :] + token_bias_b[None, :, :]
    mod_a += rng.normal(0.0, noise, size=mod_a.shape).astype(np.float32)
    mod_b += rng.normal(0.0, noise, size=mod_b.shape).astype(np.float32)
    return mod_a.astype(np.float32), mod_b.astype(np.float32), labels


def generate(output: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_classes = 8
    dim = 64
    n_tokens = 10
    # Shared latent class identity viewed through two different projections.
    latent = rng.normal(0.0, 1.0, size=(n_classes, dim)).astype(np.float32)
    qa, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    qb, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    prototypes_a = (latent @ qa).astype(np.float32)
    prototypes_b = (latent @ qb).astype(np.float32)

    arrays: dict[str, np.ndarray] = {
        "n_classes": np.array(n_classes, dtype=np.int64),
        "feature_dim": np.array(dim, dtype=np.int64),
    }
    for split, n in [("train", 2400), ("val", 480), ("test", 720)]:
        a, b, y = _make_split(rng, prototypes_a, prototypes_b, n, n_tokens, noise=1.05)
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
