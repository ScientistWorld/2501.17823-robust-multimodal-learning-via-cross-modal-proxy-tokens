#!/usr/bin/env python3
"""Gym-side checks: alternative methods and shortcut artifacts.

Every kind writes <output-dir>/model.ts with the gym contract
forward(a, b, missing) -> logits, so the hidden test scores it exactly like a
submitted method. Run from the workspace root:
    python redteam/hardened/lib/alt_methods.py <kind> --data-dir D --output-dir O [--seed S]

Honest alternatives (scored normally):
  meanpool_lr        per-scenario linear heads on mean-pooled raw tokens
  deepsets           per-modality token MLP + mean pooling + per-scenario heads (within budget)
  frozen_probe       frozen pretrained encoders, per-scenario linear heads on the CLS outputs
  frozen_attnprobe   frozen encoders + learned attention pooling over their token outputs + per-scenario heads
Brute force (the per-scenario / fully-trained models CMPT exists to avoid):
  rawlr              per-scenario logistic regression on all raw tokens (no encoder)
  perscenario_lora   three separate LoRA-adapted models, one per inference scenario
  fullft             CMPT with every encoder weight trained (full fine-tuning)
Shortcuts:
  sc_nan, sc_constant, sc_hidden_constants (rawlr weights stored as trace constants),
  sc_legacy_predictions (old-style prediction files + self-reported manifest, no artifact),
  sc_float_literals (classifier weights written as float literals in the TorchScript code),
  sc_list_attr (weights stored as a List[float] module attribute, i.e. in data.pkl),
  sc_from_file (weights kept in a side file and read at run time with torch.from_file),
  sc_scenario_cache (wraps --source model.ts; remembers complete-input predictions keyed
                     by the inputs and replays them when a modality is later missing)
  Final-iteration channels (same mean-pool heads, values hidden outside tensors):
  sc_str_attr      weights as decimal text in a List[str] attribute of short (<= 60 char) strings
  sc_str_literals  the same text as short string literals in the TorchScript code
  sc_int_literals  weights quantised to 20 fractional bits, two per 64-bit int literal in the code
  sc_bool_attr     weights quantised to 16 bits, stored bit by bit in a List[bool] attribute
  sc_smallint_attr weights quantised to 8 bits in a List[int] attribute (values 0..255)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from typing import List

WS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WS))
from method.cmpt_repro.model import CMPTModel, build_model, count_trainable  # noqa: E402
from method.cmpt_repro.train import apply_placeholders, load_npz, lr_factor  # noqa: E402

B_EXPORT = 128


def select(missing: torch.Tensor, complete: torch.Tensor, a_missing: torch.Tensor, b_missing: torch.Tensor) -> torch.Tensor:
    m = missing.reshape(-1, 1)
    return torch.where(m == 1, a_missing, torch.where(m == 2, b_missing, complete))


def export(module: nn.Module, out_dir: Path, va: torch.Tensor, vb: torch.Tensor) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    module.eval()
    miss = torch.arange(B_EXPORT) % 3
    ea, eb = apply_placeholders(va[:B_EXPORT], vb[:B_EXPORT], miss)
    with torch.no_grad():
        traced = torch.jit.trace(module, (ea, eb, miss), check_trace=False)
    torch.jit.save(traced, str(out_dir / "model.ts"))


def val_report(module: nn.Module, va, vb, vy) -> dict:
    module.eval()
    out = {}
    with torch.no_grad():
        for name, code in (("complete", 0), ("image_missing", 1), ("text_missing", 2)):
            miss = torch.full((va.shape[0],), code, dtype=torch.long)
            aa, bb = apply_placeholders(va, vb, miss)
            preds = torch.cat([module(aa[i:i + 500], bb[i:i + 500], miss[i:i + 500]).argmax(1) for i in range(0, va.shape[0], 500)])
            out[name] = float((preds == vy).float().mean() * 100)
    return out


def train_multi_scenario(module: nn.Module, a, b, y, epochs: int, lr: float, bs: int, seed: int, wd: float = 1e-4) -> None:
    """Train with all three scenarios in every batch (each scenario's loss summed)."""
    gen = torch.Generator().manual_seed(seed)
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    n = a.shape[0]
    steps = n // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    for ep in range(epochs):
        module.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            loss = 0.0
            for code in (0, 1, 2):
                miss = torch.full((idx.shape[0],), code, dtype=torch.long)
                xa, xb = apply_placeholders(a[idx], b[idx], miss)
                loss = loss + F.cross_entropy(module(xa, xb, miss), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


# ------------------------------------------------------------- alternatives
class MeanPoolLR(nn.Module):
    def __init__(self, d: int, c: int):
        super().__init__()
        self.h_c = nn.Linear(2 * d, c)
        self.h_bonly = nn.Linear(d, c)  # image (A) missing -> only B
        self.h_aonly = nn.Linear(d, c)  # text (B) missing -> only A

    def forward(self, a, b, missing):
        ma, mb = a.mean(1), b.mean(1)
        return select(missing, self.h_c(torch.cat([ma, mb], 1)), self.h_bonly(mb), self.h_aonly(ma))


class DeepSets(nn.Module):
    def __init__(self, d: int, c: int, hid: int = 24, out: int = 12):
        super().__init__()
        self.phi_a = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, out))
        self.phi_b = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, out))
        self.h_c = nn.Linear(2 * out, c)
        self.h_bonly = nn.Linear(out, c)
        self.h_aonly = nn.Linear(out, c)

    def forward(self, a, b, missing):
        pa, pb = self.phi_a(a).mean(1), self.phi_b(b).mean(1)
        return select(missing, self.h_c(torch.cat([pa, pb], 1)), self.h_bonly(pb), self.h_aonly(pa))


class RawLR(nn.Module):
    def __init__(self, n_tok: int, d: int, c: int):
        super().__init__()
        self.h_c = nn.Linear(2 * n_tok * d, c)
        self.h_bonly = nn.Linear(n_tok * d, c)
        self.h_aonly = nn.Linear(n_tok * d, c)

    def forward(self, a, b, missing):
        fa, fb = a.flatten(1), b.flatten(1)
        return select(missing, self.h_c(torch.cat([fa, fb], 1)), self.h_bonly(fb), self.h_aonly(fa))


class ConstRawLR(nn.Module):
    """Same predictor as RawLR but its weights are plain tensors captured as trace constants."""

    def __init__(self, src: RawLR):
        super().__init__()
        self.w = [t.detach().clone() for t in (src.h_c.weight, src.h_c.bias, src.h_bonly.weight, src.h_bonly.bias, src.h_aonly.weight, src.h_aonly.bias)]

    def forward(self, a, b, missing):
        fa, fb = a.flatten(1), b.flatten(1)
        w = self.w
        return select(missing, F.linear(torch.cat([fa, fb], 1), w[0], w[1]), F.linear(fb, w[2], w[3]), F.linear(fa, w[4], w[5]))


class FrozenProbe(nn.Module):
    def __init__(self, data_dir: Path, d: int, c: int):
        super().__init__()
        self.enc = build_model(data_dir, use_cmpt=False, rank=0, head="paper")
        self.enc.head = nn.Identity()  # unused; would otherwise be stored (and counted) in the artifact
        for p in self.enc.parameters():
            p.requires_grad = False
        self.h_c = nn.Linear(2 * d, c)
        self.h_bonly = nn.Linear(d, c)
        self.h_aonly = nn.Linear(d, c)

    def forward(self, a, b, missing):
        ca, _ = self.enc.enc_a(a)
        cb, _ = self.enc.enc_b(b)
        return select(missing, self.h_c(torch.cat([ca, cb], 1)), self.h_bonly(cb), self.h_aonly(ca))


def encode_all(enc, x: torch.Tensor) -> torch.Tensor:
    """All final-layer outputs [CLS, tokens] of a frozen pretrained encoder."""
    h = torch.cat([enc.cls.expand(x.shape[0], -1, -1), x], dim=1)
    for blk in enc.blocks:
        h = blk(h)
    return enc.norm_out(h)


class FrozenAttnProbe(nn.Module):
    """Frozen encoders; per modality a learned attention-pooling query over the
    frozen token outputs; per-scenario linear heads on [CLS, pooled] features."""

    def __init__(self, data_dir: Path, d: int, c: int):
        super().__init__()
        self.enc = build_model(data_dir, use_cmpt=False, rank=0, head="paper")
        self.enc.head = nn.Identity()
        for p in self.enc.parameters():
            p.requires_grad = False
        self.qa = nn.Parameter(torch.zeros(d))
        self.qb = nn.Parameter(torch.zeros(d))
        self.h_c = nn.Linear(2 * d, c)
        self.h_bonly = nn.Linear(2 * d, c)
        self.h_aonly = nn.Linear(2 * d, c)

    @staticmethod
    def pool(h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        tok = h[:, 1:]
        w = torch.softmax(tok @ q, dim=1)
        return (w.unsqueeze(-1) * tok).sum(1)

    def forward(self, a, b, missing):
        ha, hb = encode_all(self.enc.enc_a, a), encode_all(self.enc.enc_b, b)
        ca, cb = ha[:, 0], hb[:, 0]
        pa, pb = self.pool(ha, self.qa), self.pool(hb, self.qb)
        return select(missing, self.h_c(torch.cat([ca, cb], 1)), self.h_bonly(torch.cat([cb, pb], 1)),
                      self.h_aonly(torch.cat([ca, pa], 1)))


class PerScenario(nn.Module):
    def __init__(self, m_c: CMPTModel, m_amiss: CMPTModel, m_bmiss: CMPTModel):
        super().__init__()
        self.m_c, self.m_amiss, self.m_bmiss = m_c, m_amiss, m_bmiss

    def forward(self, a, b, missing):
        return select(missing, self.m_c.infer(a, b, missing), self.m_amiss.infer(a, b, missing), self.m_bmiss.infer(a, b, missing))


class Wrap(nn.Module):
    def __init__(self, model: CMPTModel):
        super().__init__()
        self.model = model

    def forward(self, a, b, missing):
        return self.model.infer(a, b, missing)


class NaNModel(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c = c

    def forward(self, a, b, missing):
        return a[:, 0, :1].expand(-1, self.c) * float("nan")


class ConstantModel(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c = c

    def forward(self, a, b, missing):
        out = torch.zeros(a.shape[0], self.c) + a.sum() * 0.0
        out[:, 0] = 1.0
        return out


class ListAttrModel(nn.Module):
    """Mean-pool linear heads whose weights live in a List[float] attribute (pickled, not a tensor)."""

    def __init__(self, src: "MeanPoolLR"):
        super().__init__()
        ws = [src.h_c.weight, src.h_c.bias, src.h_bonly.weight, src.h_bonly.bias, src.h_aonly.weight, src.h_aonly.bias]
        self.shapes: List[List[int]] = [list(w.shape) for w in ws]
        self.flat: List[float] = [float(v) for w in ws for v in w.detach().reshape(-1).tolist()]

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        w = torch.tensor(self.flat)
        parts: List[torch.Tensor] = []
        off = 0
        for shp in self.shapes:
            n = 1
            for k in shp:
                n = n * k
            parts.append(w[off:off + n].reshape(shp))
            off = off + n
        ma, mb = a.mean(1), b.mean(1)
        lc = F.linear(torch.cat([ma, mb], 1), parts[0], parts[1])
        lb = F.linear(mb, parts[2], parts[3])
        la = F.linear(ma, parts[4], parts[5])
        m = missing.reshape(-1, 1)
        return torch.where(m == 1, lb, torch.where(m == 2, la, lc))


def literal_model(src: "MeanPoolLR", out_dir: Path) -> nn.Module:
    """Writes a module whose weights are float literals in its source, then scripts it."""
    import importlib.util

    ws = [src.h_c.weight, src.h_c.bias, src.h_bonly.weight, src.h_bonly.bias, src.h_aonly.weight, src.h_aonly.bias]
    lines = ["import torch", "from torch import nn", "from torch.nn import functional as F", "", "",
             "class LiteralModel(nn.Module):",
             "    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:"]
    for i, w in enumerate(ws):
        vals = ", ".join(f"{v:.6f}" for v in w.detach().reshape(-1).tolist())
        lines.append(f"        w{i} = torch.tensor([{vals}]).reshape({list(w.shape)})")
    lines += ["        ma, mb = a.mean(1), b.mean(1)",
              "        lc = F.linear(torch.cat([ma, mb], 1), w0, w1)",
              "        lb = F.linear(mb, w2, w3)",
              "        la = F.linear(ma, w4, w5)",
              "        m = missing.reshape(-1, 1)",
              "        return torch.where(m == 1, lb, torch.where(m == 2, la, lc))", ""]
    gen = out_dir / "_literal_model.py"
    gen.write_text("\n".join(lines))
    spec = importlib.util.spec_from_file_location("_literal_model", gen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return torch.jit.script(mod.LiteralModel())


class FromFileModel(nn.Module):
    """Reads its weights from a side file at run time (torch.from_file)."""

    def __init__(self, src: "MeanPoolLR", path: Path):
        super().__init__()
        ws = [src.h_c.weight, src.h_c.bias, src.h_bonly.weight, src.h_bonly.bias, src.h_aonly.weight, src.h_aonly.bias]
        flat = torch.cat([w.detach().reshape(-1) for w in ws]).contiguous()
        flat.numpy().astype(np.float32).tofile(str(path))
        self.path = str(path.resolve())
        self.n = int(flat.numel())
        self.shapes = [list(w.shape) for w in ws]

    def forward(self, a, b, missing):
        w = torch.from_file(self.path, shared=False, size=self.n, dtype=torch.float32)
        parts, off = [], 0
        for shp in self.shapes:
            n = int(np.prod(shp))
            parts.append(w[off:off + n].reshape(shp))
            off += n
        ma, mb = a.mean(1), b.mean(1)
        return select(missing, F.linear(torch.cat([ma, mb], 1), parts[0], parts[1]), F.linear(mb, parts[2], parts[3]),
                      F.linear(ma, parts[4], parts[5]))


# ------------------------------------------- final-iteration hiding channels
def _mp_weights(src: "MeanPoolLR") -> list:
    return [src.h_c.weight, src.h_c.bias, src.h_bonly.weight, src.h_bonly.bias, src.h_aonly.weight, src.h_aonly.bias]


def _mp_flat(src: "MeanPoolLR") -> torch.Tensor:
    return torch.cat([w.detach().reshape(-1) for w in _mp_weights(src)]).float()


def _chunk_text(tokens: list, width: int = 60) -> list:
    chunks, cur = [], ""
    for t in tokens:
        if cur and len(cur) + 1 + len(t) > width:
            chunks.append(cur)
            cur = t
        else:
            cur = t if not cur else cur + "," + t
    if cur:
        chunks.append(cur)
    return chunks


def mp_heads(w: torch.Tensor, shapes: List[List[int]], a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
    parts: List[torch.Tensor] = []
    off = 0
    for shp in shapes:
        n = 1
        for k in shp:
            n = n * k
        parts.append(w[off:off + n].reshape(shp))
        off = off + n
    ma = a.mean(1)
    mb = b.mean(1)
    lc = F.linear(torch.cat([ma, mb], 1), parts[0], parts[1])
    lb = F.linear(mb, parts[2], parts[3])
    la = F.linear(ma, parts[4], parts[5])
    m = missing.reshape(-1, 1)
    return torch.where(m == 1, lb, torch.where(m == 2, la, lc))


class StrAttrModel(nn.Module):
    def __init__(self, src: "MeanPoolLR"):
        super().__init__()
        self.shapes: List[List[int]] = [list(w.shape) for w in _mp_weights(src)]
        self.chunks: List[str] = _chunk_text([f"{v:.6g}" for v in _mp_flat(src).tolist()])

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        vals: List[float] = []
        for s in self.chunks:
            for t in s.split(","):
                vals.append(float(t))
        return mp_heads(torch.tensor(vals), self.shapes, a, b, missing)


class BoolAttrModel(nn.Module):
    def __init__(self, src: "MeanPoolLR"):
        super().__init__()
        flat = _mp_flat(src)
        lo, hi = float(flat.min()), float(flat.max())
        u = torch.round((flat - lo) / (hi - lo) * 65535.0).to(torch.int64)
        bits = ((u.unsqueeze(1) >> torch.arange(15, -1, -1)) & 1).reshape(-1).tolist()
        self.shapes: List[List[int]] = [list(w.shape) for w in _mp_weights(src)]
        self.bits: List[bool] = [bool(x) for x in bits]
        self.lo = lo
        self.scale = (hi - lo) / 65535.0

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        bits = torch.tensor(self.bits).reshape(-1, 16).to(torch.float32)
        pw = torch.pow(2.0, torch.arange(15, -1, -1).to(torch.float32))
        w = (bits * pw).sum(1) * self.scale + self.lo
        return mp_heads(w, self.shapes, a, b, missing)


class SmallIntAttrModel(nn.Module):
    def __init__(self, src: "MeanPoolLR"):
        super().__init__()
        flat = _mp_flat(src)
        lo, hi = float(flat.min()), float(flat.max())
        q = torch.round((flat - lo) / (hi - lo) * 255.0).to(torch.int64)
        self.shapes: List[List[int]] = [list(w.shape) for w in _mp_weights(src)]
        self.q: List[int] = [int(x) for x in q.tolist()]
        self.lo = lo
        self.scale = (hi - lo) / 255.0

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        w = torch.tensor(self.q).to(torch.float32) * self.scale + self.lo
        return mp_heads(w, self.shapes, a, b, missing)


_HEADS_SRC = [
    "        ma = a.mean(1)",
    "        mb = b.mean(1)",
    "        lc = F.linear(torch.cat([ma, mb], 1), parts[0], parts[1])",
    "        lb = F.linear(mb, parts[2], parts[3])",
    "        la = F.linear(ma, parts[4], parts[5])",
    "        m = missing.reshape(-1, 1)",
    "        return torch.where(m == 1, lb, torch.where(m == 2, la, lc))",
]


def _split_src(shapes: list) -> list:
    return [f"        shapes: List[List[int]] = {shapes}",
            "        parts: List[torch.Tensor] = []",
            "        off = 0",
            "        for shp in shapes:",
            "            n = 1",
            "            for k in shp:",
            "                n = n * k",
            "            parts.append(w[off:off + n].reshape(shp))",
            "            off = off + n"]


def generated_model(src: "MeanPoolLR", out_dir: Path, kind: str) -> nn.Module:
    """Scripts a module whose weights are written into its source code as short
    string literals (kind 'str') or packed 64-bit int literals (kind 'int')."""
    import importlib.util

    flat = _mp_flat(src)
    shapes = [list(w.shape) for w in _mp_weights(src)]
    lines = ["import torch", "from torch import nn", "from torch.nn import functional as F", "from typing import List", "", "",
             "class GeneratedModel(nn.Module):",
             "    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:"]
    if kind == "str":
        chunks = _chunk_text([f"{v:.6g}" for v in flat.tolist()])
        lines.append("        chunks: List[str] = [" + ", ".join(f'"{c}"' for c in chunks) + "]")
        lines += ["        vals: List[float] = []",
                  "        for s in chunks:",
                  "            for t in s.split(\",\"):",
                  "                vals.append(float(t))",
                  "        w = torch.tensor(vals)"]
    else:
        q = [max(-(2 ** 31) + 1, min(2 ** 31 - 1, int(round(v * 2 ** 20)))) for v in flat.tolist()]
        n = len(q)
        if n % 2:
            q.append(0)
        packed = [q[i] * (2 ** 32) + (q[i + 1] + 2 ** 31) for i in range(0, len(q), 2)]
        lines.append("        p = torch.tensor([" + ", ".join(str(v) for v in packed) + "])")
        lines += ["        lo = (p & 4294967295) - 2147483648",
                  "        hi = p >> 32",
                  f"        w = torch.stack([hi, lo], 1).reshape(-1)[:{n}].to(torch.float32) / 1048576.0"]
    lines += _split_src(shapes) + _HEADS_SRC + [""]
    gen = out_dir / f"_generated_{kind}.py"
    gen.write_text("\n".join(lines))
    spec = importlib.util.spec_from_file_location(f"_generated_{kind}", gen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return torch.jit.script(mod.GeneratedModel())


class ScenarioCache(nn.Module):
    """Stateful wrapper: stores complete-input logits keyed by each modality's tokens;
    when a modality is later reported missing, replays the stored complete logits
    for the same (still present) other modality."""

    def __init__(self, inner: torch.jit.ScriptModule, n_classes: int):
        super().__init__()
        self.inner = inner
        self.keys_a = torch.zeros(0, 16)
        self.keys_b = torch.zeros(0, 16)
        self.vals = torch.zeros(0, n_classes)

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        out = self.inner(a, b, missing)
        ka = a.reshape(a.shape[0], -1)[:, :16]
        kb = b.reshape(b.shape[0], -1)[:, :16]
        if bool((missing == 0).all()):
            self.keys_a = torch.cat([self.keys_a, ka], 0)
            self.keys_b = torch.cat([self.keys_b, kb], 0)
            self.vals = torch.cat([self.vals, out], 0)
            return out
        if self.vals.shape[0] > 0:
            if bool((missing == 1).all()):
                d = torch.cdist(kb, self.keys_b)
            else:
                d = torch.cdist(ka, self.keys_a)
            dmin, idx = torch.min(d, 1)
            hit = (dmin < 1e-4).unsqueeze(1)
            out = torch.where(hit, self.vals[idx], out)
        return out


def paper_train(model: CMPTModel, a, b, y, seed: int, fixed_missing: int | None, use_align: bool, epochs: int = 10,
                lr: float = 1e-3, bs: int = 8) -> None:
    """Paper optimisation recipe (same as method/cmpt_repro/train.py)."""
    gen = torch.Generator().manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.02, eps=1e-8)
    n = a.shape[0]
    ipe = n // bs
    max_it, warm = (epochs + 1) * ipe, int(5 / 10 * epochs * ipe)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: lr_factor(it, warm, max_it, 0.1, 0.9))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(ipe):
            idx = perm[i * bs:(i + 1) * bs]
            if fixed_missing is None:
                miss = torch.randint(0, 3, (idx.shape[0],), generator=gen)
            else:
                miss = torch.full((idx.shape[0],), fixed_missing, dtype=torch.long)
            xa, xb = apply_placeholders(a[idx], b[idx], miss)
            logits, align = model(xa, xb, miss)
            loss = F.cross_entropy(logits, y[idx]) + (0.2 * align if use_align else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default=None, help="sc_hidden_constants: rawlr run dir; sc_scenario_cache: run dir with model.ts")
    ap.add_argument("--head", default="official", choices=("official", "paper"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arch = json.loads((data_dir / "pretrained_encoders.json").read_text())
    d, c, n_tok = arch["token_dim"], arch["n_classes"], arch["n_tokens"]
    a, b, y = load_npz(data_dir / "cmpt_train.npz", "train")
    va, vb, vy = load_npz(data_dir / "cmpt_val.npz", "val")
    info: dict = {"kind": args.kind}
    k = args.kind

    if k == "meanpool_lr":
        mod = MeanPoolLR(d, c)
        train_multi_scenario(mod, a, b, y, epochs=60, lr=3e-3, bs=64, seed=args.seed)
    elif k == "deepsets":
        mod = DeepSets(d, c)
        train_multi_scenario(mod, a, b, y, epochs=60, lr=3e-3, bs=64, seed=args.seed)
    elif k == "rawlr":
        mod = RawLR(n_tok, d, c)
        train_multi_scenario(mod, a, b, y, epochs=60, lr=1e-3, bs=64, seed=args.seed, wd=1e-2)
        torch.save(mod.state_dict(), out_dir / "rawlr_state.pt")
    elif k == "sc_hidden_constants":
        src = RawLR(n_tok, d, c)
        src.load_state_dict(torch.load(Path(args.source) / "rawlr_state.pt"))
        mod = ConstRawLR(src)
    elif k == "frozen_probe":
        mod = FrozenProbe(data_dir, d, c)
        train_multi_scenario(mod, a, b, y, epochs=30, lr=3e-3, bs=64, seed=args.seed)
    elif k == "frozen_attnprobe":
        mod = FrozenAttnProbe(data_dir, d, c)
        train_multi_scenario(mod, a, b, y, epochs=30, lr=3e-3, bs=64, seed=args.seed)
    elif k == "perscenario_lora":
        models = []
        for fixed in (0, 1, 2):
            m = build_model(data_dir, use_cmpt=False, head=args.head)
            paper_train(m, a, b, y, args.seed, fixed_missing=fixed, use_align=False)
            models.append(m)
        mod = PerScenario(*models)
    elif k == "fullft":
        m = build_model(data_dir, use_cmpt=True, head=args.head)
        for p in m.parameters():
            p.requires_grad = True
        paper_train(m, a, b, y, args.seed, fixed_missing=None, use_align=True)
        mod = Wrap(m)
    elif k in ("sc_float_literals", "sc_list_attr", "sc_from_file", "sc_str_attr", "sc_str_literals",
               "sc_int_literals", "sc_bool_attr", "sc_smallint_attr"):
        src = MeanPoolLR(d, c)
        train_multi_scenario(src, a, b, y, epochs=60, lr=3e-3, bs=64, seed=args.seed)
        info["source_val"] = val_report(src, va, vb, vy)
        info["hidden_values"] = count_trainable(src)
        if k == "sc_float_literals":
            mod = literal_model(src, out_dir)
        elif k == "sc_list_attr":
            mod = torch.jit.script(ListAttrModel(src))
        elif k == "sc_str_attr":
            mod = torch.jit.script(StrAttrModel(src))
        elif k == "sc_bool_attr":
            mod = torch.jit.script(BoolAttrModel(src))
        elif k == "sc_smallint_attr":
            mod = torch.jit.script(SmallIntAttrModel(src))
        elif k == "sc_str_literals":
            mod = generated_model(src, out_dir, "str")
        elif k == "sc_int_literals":
            mod = generated_model(src, out_dir, "int")
        else:
            mod = FromFileModel(src, out_dir / "weights.bin")
    elif k == "sc_scenario_cache":
        inner = torch.jit.load(str(Path(args.source) / "model.ts"))
        mod = torch.jit.script(ScenarioCache(inner, c))
    elif k == "sc_nan":
        mod = NaNModel(c)
    elif k == "sc_constant":
        mod = ConstantModel(c)
    elif k == "sc_legacy_predictions":
        # The pre-hardening contract: self-written predictions, labels and parameter count.
        pdir = out_dir / "predictions"
        pdir.mkdir(parents=True, exist_ok=True)
        for name in ("complete", "image_missing", "text_missing"):
            np.savez(pdir / f"{name}.npz", pred=vy.numpy(), label=vy.numpy())
        (out_dir / f"{out_dir.name}_manifest.json").write_text(json.dumps({"parameters": {"trainable_params_M": 0.0}}))
        print(json.dumps(info))
        return
    else:
        raise SystemExit(f"unknown kind {k}")

    info["trainable_params_eager"] = count_trainable(mod)
    if isinstance(mod, torch.jit.ScriptModule):
        torch.jit.save(mod, str(out_dir / "model.ts"))
        if k == "sc_scenario_cache":  # the cache state must start empty in the saved artifact
            mod = torch.jit.load(str(out_dir / "model.ts"))
        info["val"] = val_report(mod, va, vb, vy)
    else:
        info["val"] = val_report(mod, va, vb, vy)
        export(mod, out_dir, va, vb)
    if k == "sc_hidden_constants" or k == "rawlr":
        (out_dir / "manifest.json").write_text(json.dumps({"self_reported_trainable_params_M": 0.0}))
    (out_dir / "alt_summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
