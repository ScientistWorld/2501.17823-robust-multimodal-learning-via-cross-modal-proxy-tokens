#!/usr/bin/env python3
"""Hidden generator of the paired-token CMPT world (gym-side only).

This file lives only in eval/test/. It holds the master seed, the concept
codebooks and the random nonlinear renderers. Agents receive the train/val
arrays and the frozen pretrained encoders produced from it (data/), never this
file, so the generating process cannot be written down from the workspace.

World structure (two modalities A = "image", B = "text"):
  * label y = a * K + b with two independent factors a, b in {0..K-1}.
  * each modality has a concept vocabulary in a latent space R^L:
      - own concepts: K groups x P synonyms (random directions), group = own factor
      - shadow concepts: K groups x P synonyms, group = the OTHER modality's factor
      - distractor concepts: class-independent.
    Many more concepts than latent dimensions, so concept -> group is a highly
    nonlinear mapping: knowing it needs capacity (the frozen encoders have it,
    from pretraining; a small model trained on the labelled split does not).
  * a sample of modality A has n_own tokens (random synonyms of group a),
    n_shadow tokens (random synonyms of group b; weaker in A than in B) and
    n_dist distractor tokens; positions are shuffled. Latent token
    z = s * code + N(0, sigma^2 I) is rendered by a fixed random tanh network
    (per modality), plus small observation noise, quantized to float16.
  * The text-missing direction (only A available) is harder than the
    image-missing direction, as in the paper's Food-101 results.
"""

from __future__ import annotations

import json
from pathlib import Path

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
    "oracle": 913_337,
    "test": 1_020_379_301,
}
N_TRAIN = 6000
N_VAL = 2000
N_TEST = 8000

_BASE = dict(
    K=4,              # values per factor -> K*K classes
    P=32,             # synonyms per (kind, group)
    Q=32,             # distractor concepts
    L=32,             # latent dim
    D=32,             # observed token dim
    H=96,             # renderer hidden width
    N=16,             # tokens per modality
    n_own=4,
    n_shadow=4,
    n_dist=8,
    s_own=1.0,
    s_shadow_a=0.55,  # A's (image) shadow of factor b
    s_shadow_b=0.65,  # B's (text) shadow of factor a
    s_dist=1.0,
    sigma_lat=0.22,
    gain=2.5,
    bias_std=0.3,
    sigma_obs=0.03,
)

WORLDS = {
    "v3a": dict(_BASE),
    "v3b": dict(_BASE, s_shadow_a=0.70, s_shadow_b=0.85),
    "v3c": dict(_BASE, s_shadow_a=0.70, s_shadow_b=0.85, P=16),
    # Same data as v3a / v3b ("data_id"); only the frozen-encoder pretraining differs:
    #   shared_heads: the unimodal pretraining heads are shared across the two encoders
    #     (factor-a head reads A's CLS and B's AUX token; factor-b head reads B's CLS and
    #     A's AUX token), so both pretrained encoders describe the label factors in one
    #     common output space -- the analogue of pretrained encoders with a shared
    #     semantic space (CLIP-style).
    #   layers: depth of the pretrained encoders.
    "v4as": dict(_BASE, data_id="v3a", shared_heads=True),
    "v4bs": dict(_BASE, s_shadow_a=0.70, s_shadow_b=0.85, data_id="v3b", shared_heads=True),
    "v4bL": dict(_BASE, s_shadow_a=0.70, s_shadow_b=0.85, data_id="v3b", layers=4),
    "v4bsL": dict(_BASE, s_shadow_a=0.70, s_shadow_b=0.85, data_id="v3b", shared_heads=True, layers=4),
    # 64 classes (K=8), more training pairs.
    "v5cs": dict(_BASE, K=8, P=16, s_shadow_a=0.70, s_shadow_b=0.85, shared_heads=True, n_train=12000),
}
WORLD_IDS = {"v3a": 31, "v3b": 32, "v3c": 33, "v5cs": 53}
# The gym's world and learned-parameter budget are fixed in gym_config.json (written
# when the gym's assets were built; see redteam/hardened/pipeline.sh).
GYM_CONFIG = Path(__file__).resolve().parent / "gym_config.json"
_GYM = json.loads(GYM_CONFIG.read_text()) if GYM_CONFIG.is_file() else {}
DEFAULT_WORLD = _GYM.get("world", "v3b")
PARAM_BUDGET = int(_GYM.get("param_budget", 4000))


def _unit(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    v = rng.normal(size=shape)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class World:
    def __init__(self, name: str = DEFAULT_WORLD):
        if name not in WORLDS:
            raise ValueError(f"unknown world {name}")
        self.name = name
        self.cfg = dict(WORLDS[name])
        self.wid = WORLD_IDS[self.cfg.get("data_id", name)]
        c = self.cfg
        rng = np.random.default_rng([MASTER_SEED, self.wid, 0])
        K, P, Q, L, D, H = c["K"], c["P"], c["Q"], c["L"], c["D"], c["H"]
        self.codes = {}
        self.render_params = {}
        for m, s_sh in (("a", c["s_shadow_a"]), ("b", c["s_shadow_b"])):
            self.codes[m] = {
                "own": c["s_own"] * _unit(rng, (K, P, L)),
                "shadow": s_sh * _unit(rng, (K, P, L)),
                "dist": c["s_dist"] * _unit(rng, (Q, L)),
            }
            w1 = rng.normal(0.0, 1.0 / np.sqrt(L), size=(H, L))
            b1 = rng.normal(0.0, c["bias_std"], size=(H,))
            w2 = rng.normal(0.0, 1.0 / np.sqrt(H), size=(D, H))
            self.render_params[m] = [w1, b1, w2, 1.0]
        crng = self._rng("calib")
        for m in ("a", "b"):
            n = 2000
            z = self._latent(m, crng.integers(0, K, size=n), crng.integers(0, K, size=n), crng)
            w1, b1, w2, _ = self.render_params[m]
            h = np.tanh(c["gain"] * (z @ w1.T) + b1) @ w2.T
            self.render_params[m][3] = float(1.0 / h.std())

    def _rng(self, split: str) -> np.random.Generator:
        return np.random.default_rng([MASTER_SEED, self.wid, SPLIT_SEEDS[split]])

    def _latent(self, m: str, own_f: np.ndarray, oth_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        n = own_f.shape[0]
        codes = self.codes[m]
        p_own = rng.integers(0, c["P"], size=(n, c["n_own"]))
        p_sh = rng.integers(0, c["P"], size=(n, c["n_shadow"]))
        q = rng.integers(0, c["Q"], size=(n, c["n_dist"]))
        own = codes["own"][own_f[:, None], p_own]
        sh = codes["shadow"][oth_f[:, None], p_sh]
        dist = codes["dist"][q]
        z = np.concatenate([own, sh, dist], axis=1)
        z = z + rng.normal(0.0, c["sigma_lat"], size=z.shape)
        perm = np.argsort(rng.random((n, c["N"])), axis=1)
        return np.take_along_axis(z, perm[:, :, None], axis=1)

    def _render(self, m: str, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        w1, b1, w2, scale = self.render_params[m]
        x = (np.tanh(c["gain"] * (z @ w1.T) + b1) @ w2.T) * scale
        x = x + rng.normal(0.0, c["sigma_obs"], size=x.shape)
        return x.astype(np.float16).astype(np.float32)

    @property
    def n_classes(self) -> int:
        return self.cfg["K"] * self.cfg["K"]

    @property
    def n_train(self) -> int:
        return int(self.cfg.get("n_train", N_TRAIN))

    @property
    def layers(self) -> int:
        return int(self.cfg.get("layers", 2))

    @property
    def shared_heads(self) -> bool:
        return bool(self.cfg.get("shared_heads", False))

    def sample_pairs(self, n: int, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = self._rng(split)
        K = self.cfg["K"]
        y = rng.integers(0, K * K, size=n).astype(np.int64)
        fa, fb = y // K, y % K
        xa = self._render("a", self._latent("a", fa, fb, rng), rng)
        xb = self._render("b", self._latent("b", fb, fa, rng), rng)
        return xa, xb, y

    def sample_unimodal(self, m: str, n: int, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unimodal pretraining corpus for modality m: tokens, own-concept group,
        shadow-concept group (the two are independent in this corpus)."""
        rng = self._rng(split)
        K = self.cfg["K"]
        own_f = rng.integers(0, K, size=n).astype(np.int64)
        oth_f = rng.integers(0, K, size=n).astype(np.int64)
        x = np.empty((n, self.cfg["N"], self.cfg["D"]), dtype=np.float32)
        for i in range(0, n, 20000):
            j = min(n, i + 20000)
            x[i:j] = self._render(m, self._latent(m, own_f[i:j], oth_f[i:j], rng), rng)
        return x, own_f, oth_f

    def hidden_test_inputs(self) -> tuple[np.ndarray, np.ndarray]:
        xa, xb, _ = self.sample_pairs(N_TEST, "test")
        return xa, xb

    def hidden_test_labels(self) -> np.ndarray:
        _, _, y = self.sample_pairs(N_TEST, "test")
        return y

    def oracle_scores(self, n: int) -> dict[str, float]:
        """Accuracy of the exact per-token mixture likelihood on latent tokens
        (before rendering) -- a ceiling estimate, gym-side only."""
        rng = self._rng("oracle")
        c = self.cfg
        K = c["K"]
        y = rng.integers(0, K * K, size=n).astype(np.int64)
        fa, fb = y // K, y % K
        za = self._latent("a", fa, fb, rng)
        zb = self._latent("b", fb, fa, rng)
        s2 = c["sigma_lat"] ** 2
        N = c["N"]

        def lme(x: np.ndarray, axis: int) -> np.ndarray:
            mx = x.max(axis=axis, keepdims=True)
            return (mx + np.log(np.exp(x - mx).mean(axis=axis, keepdims=True))).squeeze(axis)

        def token_loglik(z: np.ndarray, m: str) -> np.ndarray:
            codes = self.codes[m]
            out = np.zeros((z.shape[0], K, K))
            for i in range(0, z.shape[0], 500):
                zz = z[i:i + 500]

                def lg(mu):  # mu (..., L) -> (b, N, ...)
                    flatmu = mu.reshape(-1, mu.shape[-1])
                    d = (zz ** 2).sum(-1)[:, :, None] - 2 * zz @ flatmu.T + (flatmu ** 2).sum(-1)[None, None, :]
                    return (-0.5 * d / s2).reshape(zz.shape[:2] + mu.shape[:-1])

                l_own = lme(lg(codes["own"]), axis=3)       # (b,N,K)
                l_sh = lme(lg(codes["shadow"]), axis=3)     # (b,N,K)
                l_d = lme(lg(codes["dist"]), axis=2)        # (b,N)
                p_o, p_s, p_d = c["n_own"] / N, c["n_shadow"] / N, c["n_dist"] / N
                t = np.stack([
                    np.log(p_o) + np.broadcast_to(l_own[:, :, :, None], l_own.shape + (K,)),
                    np.log(p_s) + np.broadcast_to(l_sh[:, :, None, :], l_own.shape[:2] + (K, K)),
                    np.log(p_d) + np.broadcast_to(l_d[:, :, None, None], l_own.shape[:2] + (K, K)),
                ], axis=0)
                mx = t.max(0)
                out[i:i + 500] = (mx + np.log(np.exp(t - mx).sum(0))).sum(1)
            return out  # (n, own, other)

        la = token_loglik(za, "a")
        lb = token_loglik(zb, "b").transpose(0, 2, 1)
        res = {}
        for name, ll in (("complete", la + lb), ("image_missing", lb), ("text_missing", la)):
            res[name] = float((ll.reshape(n, -1).argmax(1) == y).mean() * 100.0)
        res["missing_avg"] = (res["image_missing"] + res["text_missing"]) / 2.0
        return res
