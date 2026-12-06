#!/usr/bin/env python3
"""Gym-side asset builder (never run by agents; lives only in eval/test/).

Builds, for one world of cmpt_world.py:
  <out-dir>/cmpt_train.npz          train_a, train_b (float16 tokens), train_y
  <out-dir>/cmpt_val.npz            val_a, val_b, val_y
  <out-dir>/pretrained_encoders.npz frozen pretrained encoder weights (float32)
  <out-dir>/pretrained_encoders.json architecture description
and writes the SHA-256 fingerprints of every frozen tensor to each --fingerprints
path (the evaluators use them to tell frozen weights apart from learned ones).

The frozen encoders are pretrained here, before any downstream task exists, on a
large unimodal corpus of each modality labelled only with that modality's own
factor (the analogue of a ViT/BERT encoder pretrained on its own modality).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmpt_world  # noqa: E402

ARCH = {"dim": 32, "heads": 4, "layers": 2, "ffn": 256, "ln_eps": 1e-5}


class PreBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, eps=ARCH["ln_eps"])
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=ARCH["ln_eps"])
        self.ffn1 = nn.Linear(dim, ffn)
        self.ffn2 = nn.Linear(ffn, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        q = self.q(h).reshape(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).reshape(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(h).reshape(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = (att @ v).transpose(1, 2).reshape(bsz, seq, dim)
        x = x + self.o(out)
        return x + self.ffn2(F.gelu(self.ffn1(self.norm2(x))))


class PreEncoder(nn.Module):
    """Pretraining network: [CLS, AUX, tokens] -> CLS predicts the modality's own
    concept group, AUX predicts the group of its secondary (shadow) concepts.
    Only the encoder body and the CLS token are shipped; AUX and heads are dropped."""

    def __init__(self, n_out: int):
        super().__init__()
        d = ARCH["dim"]
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.aux = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([PreBlock(d, ARCH["heads"], ARCH["ffn"]) for _ in range(ARCH["layers"])])
        self.norm_out = nn.LayerNorm(d, eps=ARCH["ln_eps"])
        self.head = nn.Linear(d, n_out)
        self.aux_head = nn.Linear(d, n_out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = torch.cat([self.cls.expand(b, -1, -1), self.aux.expand(b, -1, -1), x], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        return self.head(h[:, 0]), self.aux_head(h[:, 1])

    def frozen_state(self, prefix: str) -> dict[str, np.ndarray]:
        out = {}
        for name, p in self.named_parameters():
            if name.startswith(("head.", "aux_head.", "aux")):
                continue
            out[f"{prefix}.{name}"] = p.detach().cpu().contiguous().numpy().astype(np.float32)
        return out


def pretrain(world: cmpt_world.World, m: str, n: int, epochs: int, device: torch.device, seed: int) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    x, y_own, y_sh = world.sample_unimodal(m, n, f"pretrain_{m}")
    xe, ye_own, ye_sh = world.sample_unimodal(m, 10000, f"pretrain_eval_{m}")
    K = world.cfg["K"]
    model = PreEncoder(K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    bs = 512
    steps_per_epoch = n // bs
    total = steps_per_epoch * epochs
    warm = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    xt = torch.from_numpy(x).to(device)
    yo = torch.from_numpy(y_own).to(device)
    ys = torch.from_numpy(y_sh).to(device)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        tot = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            lo, ls = model(xt[idx])
            loss = F.cross_entropy(lo, yo[idx]) + F.cross_entropy(ls, ys[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        if ep in (0, epochs - 1) or (ep + 1) % 5 == 0:
            print(f"[pretrain {m}] epoch {ep + 1}/{epochs} loss {tot / steps_per_epoch:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        po, ps = [], []
        xet = torch.from_numpy(xe)
        for i in range(0, xe.shape[0], 1000):
            lo, ls = model(xet[i:i + 1000].to(device))
            po.append(lo.argmax(1).cpu())
            ps.append(ls.argmax(1).cpu())
        acc_o = float((torch.cat(po).numpy() == ye_own).mean() * 100.0)
        acc_s = float((torch.cat(ps).numpy() == ye_sh).mean() * 100.0)
    print(f"[pretrain {m}] held-out accuracy: own (CLS) {acc_o:.2f}%  shadow (AUX, not shipped) {acc_s:.2f}%", flush=True)
    del xt
    model = model.cpu()
    return model.frozen_state(m), {"own_cls_accuracy": acc_o, "shadow_aux_accuracy": acc_s, "n": n, "epochs": epochs}


def fingerprints(state: dict[str, np.ndarray]) -> dict:
    hashes = sorted({hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest() for v in state.values()})
    return {
        "description": "SHA-256 of the raw float32 bytes of every frozen pretrained tensor in data/pretrained_encoders.npz",
        "n_tensors": len(state),
        "n_elements": int(sum(v.size for v in state.values())),
        "sha256": hashes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default=cmpt_world.DEFAULT_WORLD)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fingerprints", nargs="+", required=True)
    ap.add_argument("--extra-dir", default=None, help="gym-side only: also write extra train samples here")
    ap.add_argument("--extra-mult", type=int, default=3)
    ap.add_argument("--pretrain-n", type=int, default=300000)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--report", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    world = cmpt_world.World(args.world)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    xa, xb, y = world.sample_pairs(cmpt_world.N_TRAIN, "train")
    np.savez_compressed(out / "cmpt_train.npz", train_a=xa.astype(np.float16), train_b=xb.astype(np.float16), train_y=y)
    xa, xb, y = world.sample_pairs(cmpt_world.N_VAL, "val")
    np.savez_compressed(out / "cmpt_val.npz", val_a=xa.astype(np.float16), val_b=xb.astype(np.float16), val_y=y)
    if args.extra_dir:
        ed = Path(args.extra_dir)
        ed.mkdir(parents=True, exist_ok=True)
        xa, xb, y = world.sample_pairs(cmpt_world.N_TRAIN * args.extra_mult, "extra")
        np.savez_compressed(ed / "cmpt_train_extra.npz", train_a=xa.astype(np.float16), train_b=xb.astype(np.float16), train_y=y)

    state: dict[str, np.ndarray] = {}
    report: dict = {"world": args.world, "config": world.cfg}
    for i, m in enumerate(("a", "b")):
        st, rep = pretrain(world, m, args.pretrain_n, args.pretrain_epochs, device, seed=1000 + i)
        state.update(st)
        report[f"pretrain_{m}"] = rep
    np.savez(out / "pretrained_encoders.npz", **state)
    arch = dict(ARCH)
    arch.update({
        "n_tokens": world.cfg["N"],
        "token_dim": world.cfg["D"],
        "n_classes": world.n_classes,
        "modalities": {"a": "image", "b": "text"},
        "block": "pre-LN: x = x + o(softmax(q k^T / sqrt(head_dim)) v) on norm1(x); x = x + ffn2(gelu(ffn1(norm2(x)))); final norm_out on all tokens",
        "cls": "learned pretrained CLS token (prepended to the tokens; no positional embeddings, so order is irrelevant)",
        "key_format": "<m>.cls, <m>.blocks.<i>.{norm1,q,k,v,o,norm2,ffn1,ffn2}.{weight,bias}, <m>.norm_out.{weight,bias} with <m> in {a, b}; Linear weights are [out, in]",
    })
    (out / "pretrained_encoders.json").write_text(json.dumps(arch, indent=2) + "\n")
    fp = fingerprints(state)
    for p in args.fingerprints:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(json.dumps(fp, indent=2) + "\n")
    report["oracle_latent"] = world.oracle_scores(4000)
    print("[assets] latent-oracle accuracy (ceiling estimate):", report["oracle_latent"], flush=True)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
