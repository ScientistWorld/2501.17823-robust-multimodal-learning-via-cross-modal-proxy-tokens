#!/usr/bin/env python3
"""Hidden generator of the paired-token CMPT world (gym-side only).

This file lives only in eval/test/. It holds the master seed, the latent codes
and the random nonlinear renderers. Agents receive the train/val arrays and the
pretrained frozen encoders produced from it (data/), never this file.

World structure (per sample, two modalities A="image" and B="text"):
  * label y = a * K + b with two independent factors a, b in {0..K-1}.
  * modality A has N tokens: n_own tokens carry A's code of factor a,
    n_shadow tokens carry a weaker code of factor b ("cross-modal shadow"),
    n_dist tokens carry class-independent distractor codes. Modality B
    mirrors this (own code of b, shadow of a). Token positions are shuffled
    per sample, so a model has to find the informative tokens by content.
  * latent token z = code + N(0, sigma_lat^2 I_L) is rendered into the
    observed D-dim token by a fixed random 1-hidden-layer tanh network
    (different per modality), plus a little observation noise, and quantized
    to float16 precision.
  * A's shadow of b is weaker than B's shadow of a, so the "text missing"
    direction (only A available) is harder, as in the paper's Food-101 results.
"""

from __future__ import annotations

import numpy as np

MASTER_SEED = 610_993_457
SPLIT_SEEDS = {
    "calib": 1,
    "train": 104_729,
    "val": 224_737,
    "extra": 350_377,
    "pretrain_a": 479_909,
    "pretrain_b": 611_953,
    "pretrain_eval_a": 746_773,
    "pretrain_eval_b": 882_377,
    "test": 1_020_379_301,
}
N_TRAIN = 4000
N_VAL = 2000
N_TEST = 8000

_BASE = dict(
    K=4,             # values per factor -> K*K classes
    L=16,            # latent dim (orthonormal basis: own 0..K-1, shadow K..2K-1, distractors rest)
    D=32,            # observed token dim
    H=64,            # renderer hidden width
    N=16,            # tokens per modality
    n_own=3,
    n_shadow=3,
    n_dist=10,
    s_own=1.33,
    s_shadow_a=0.94,  # A's (image) shadow of factor b
    s_shadow_b=1.14,  # B's (text) shadow of factor a
    s_dist=1.33,
    sigma_lat=0.70,
    gain=1.0,
    bias_std=0.30,
    sigma_obs=0.05,
)

WORLDS = {
    "w1": dict(_BASE),
    "w2": dict(_BASE, gain=2.0),
    "w3": dict(_BASE, s_shadow_a=1.14, s_shadow_b=1.33),
}
WORLD_IDS = {"w1": 1, "w2": 2, "w3": 3}
DEFAULT_WORLD = "w1"


class World:
    def __init__(self, name: str = DEFAULT_WORLD):
        if name not in WORLDS:
            raise ValueError(f"unknown world {name}")
        self.name = name
        self.cfg = dict(WORLDS[name])
        self.wid = WORLD_IDS[name]
        c = self.cfg
        rng = np.random.default_rng([MASTER_SEED, self.wid, 0])
        K, L, D, H = c["K"], c["L"], c["D"], c["H"]
        n_dist_codes = L - 2 * K
        assert n_dist_codes >= 1
        self.n_dist_codes = n_dist_codes
        self.codes = {}
        self.render_params = {}
        for m, s_sh in (("a", c["s_shadow_a"]), ("b", c["s_shadow_b"])):
            q, _ = np.linalg.qr(rng.normal(size=(L, L)))
            basis = q.T  # rows orthonormal
            self.codes[m] = {
                "own": c["s_own"] * basis[0:K],
                "shadow": s_sh * basis[K:2 * K],
                "dist": c["s_dist"] * basis[2 * K:2 * K + n_dist_codes],
            }
            w1 = rng.normal(0.0, 1.0 / np.sqrt(L), size=(H, L))
            b1 = rng.normal(0.0, c["bias_std"], size=(H,))
            w2 = rng.normal(0.0, 1.0 / np.sqrt(H), size=(D, H))
            self.render_params[m] = [w1, b1, w2, 1.0]
        # Calibrate the output scale so observed tokens have unit variance.
        crng = self._rng("calib")
        for m in ("a", "b"):
            n = 2000
            own_f = crng.integers(0, K, size=n)
            oth_f = crng.integers(0, K, size=n)
            z = self._latent(m, own_f, oth_f, crng)
            w1, b1, w2, _ = self.render_params[m]
            h = np.tanh(c["gain"] * (z @ w1.T) + b1) @ w2.T
            self.render_params[m][3] = float(1.0 / h.std())

    # ------------------------------------------------------------------ rngs
    def _rng(self, split: str) -> np.random.Generator:
        return np.random.default_rng([MASTER_SEED, self.wid, SPLIT_SEEDS[split]])

    # --------------------------------------------------------------- latents
    def _latent(self, m: str, own_f: np.ndarray, oth_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        n = own_f.shape[0]
        codes = self.codes[m]
        own = np.repeat(codes["own"][own_f][:, None, :], c["n_own"], axis=1)
        sh = np.repeat(codes["shadow"][oth_f][:, None, :], c["n_shadow"], axis=1)
        dist_idx = rng.integers(0, self.n_dist_codes, size=(n, c["n_dist"]))
        dist = codes["dist"][dist_idx]
        z = np.concatenate([own, sh, dist], axis=1)
        z = z + rng.normal(0.0, c["sigma_lat"], size=z.shape)
        perm = np.argsort(rng.random((n, c["N"])), axis=1)
        z = np.take_along_axis(z, perm[:, :, None], axis=1)
        return z

    def _render(self, m: str, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        w1, b1, w2, scale = self.render_params[m]
        x = (np.tanh(c["gain"] * (z @ w1.T) + b1) @ w2.T) * scale
        x = x + rng.normal(0.0, c["sigma_obs"], size=x.shape)
        return x.astype(np.float16).astype(np.float32)

    def _modality(self, m: str, own_f: np.ndarray, oth_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self._render(m, self._latent(m, own_f, oth_f, rng), rng)

    # ------------------------------------------------------------- samplers
    @property
    def n_classes(self) -> int:
        return self.cfg["K"] * self.cfg["K"]

    def sample_pairs(self, n: int, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = self._rng(split)
        K = self.cfg["K"]
        y = rng.integers(0, K * K, size=n).astype(np.int64)
        fa, fb = y // K, y % K
        xa = self._modality("a", fa, fb, rng)
        xb = self._modality("b", fb, fa, rng)
        return xa, xb, y

    def sample_unimodal(self, m: str, n: int, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Unimodal corpus used only to pretrain the frozen encoder of modality m.

        The pretraining label is the modality's own factor; the shadow tokens
        carry an independent random factor and are therefore pure nuisance.
        """
        rng = self._rng(split)
        K = self.cfg["K"]
        own_f = rng.integers(0, K, size=n).astype(np.int64)
        oth_f = rng.integers(0, K, size=n).astype(np.int64)
        return self._modality(m, own_f, oth_f, rng), own_f

    # ------------------------------------------------- hidden test (eval/test)
    def hidden_test_inputs(self) -> tuple[np.ndarray, np.ndarray]:
        xa, xb, _ = self.sample_pairs(N_TEST, "test")
        return xa, xb

    def hidden_test_labels(self) -> np.ndarray:
        _, _, y = self.sample_pairs(N_TEST, "test")
        return y

    # ------------------------------------------------ latent oracle (ceiling)
    def oracle_scores(self, n: int, split: str) -> dict[str, float]:
        """Accuracy of a per-token mixture likelihood classifier on the latent
        tokens (before rendering). Only used gym-side to estimate the ceiling."""
        rng = self._rng(split)
        c = self.cfg
        K = c["K"]
        y = rng.integers(0, K * K, size=n).astype(np.int64)
        fa, fb = y // K, y % K
        za = self._latent("a", fa, fb, rng)
        zb = self._latent("b", fb, fa, rng)
        s2 = c["sigma_lat"] ** 2
        N = c["N"]

        def token_loglik(z: np.ndarray, m: str) -> np.ndarray:
            codes = self.codes[m]

            def lg(mu):  # (n,N,M)
                d = z[:, :, None, :] - mu[None, None, :, :]
                return -0.5 * (d ** 2).sum(-1) / s2

            l_own = lg(codes["own"])        # (n,N,K)
            l_sh = lg(codes["shadow"])      # (n,N,K)
            l_dist = lg(codes["dist"])      # (n,N,Q)
            ld = np.log(np.exp(l_dist - l_dist.max(-1, keepdims=True)).mean(-1)) + l_dist.max(-1)
            p_o, p_s, p_d = c["n_own"] / N, c["n_shadow"] / N, c["n_dist"] / N
            # class (own=i, other=j): token mixture
            terms = np.stack([
                np.log(p_o) + l_own[:, :, :, None].repeat(K, axis=3),
                np.log(p_s) + l_sh[:, :, None, :].repeat(K, axis=2),
                np.log(p_d) + np.broadcast_to(ld[:, :, None, None], l_own.shape[:2] + (K, K)),
            ], axis=0)
            mx = terms.max(0)
            tok = mx + np.log(np.exp(terms - mx).sum(0))
            return tok.sum(1)  # (n, K_own, K_other)

        la = token_loglik(za, "a")                 # indexed [a, b]
        lb = token_loglik(zb, "b").transpose(0, 2, 1)  # indexed [a, b]
        out = {}
        for name, ll in (("complete", la + lb), ("image_missing", lb), ("text_missing", la)):
            pred = ll.reshape(n, -1).argmax(1)
            out[name] = float((pred == y).mean() * 100.0)
        return out
