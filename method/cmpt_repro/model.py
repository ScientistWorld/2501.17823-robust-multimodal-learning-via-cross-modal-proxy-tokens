"""Compact CMPT (cross-modal proxy tokens) on frozen pretrained token encoders.

Paper computation (arXiv 2501.17823, Sec. 3):
  * Eq. 2: each modality's input is [CMPT_m, CLS_m, tokens_m].
  * Eq. 3: the pretrained encoder is frozen and adapted with rank-1 LoRA on the
    query/key/value/output projections of every attention block.
  * Eq. 4: alignment loss = MSE(CMPT_a, CLS_b) + MSE(CMPT_b, CLS_a) on samples
    where both modalities are present.
  * Eq. 5: gating + additive fusion: CLS_a + CLS_b if complete,
    CLS_b + CMPT_b if a is missing, CLS_a + CMPT_a if b is missing.
  * Eq. 6: linear classifier head on the fused token.
The frozen encoder weights (including the pretrained CLS token) are loaded from
data/pretrained_encoders.npz.

Two output paths are implemented (``head``):
  * "paper": Eq. 4/5 as written in the paper -- CLS/CMPT outputs taken after the
    encoder's frozen final LayerNorm, fusion = sum, L_align = sum of the two MSEs.
  * "official": the authors' released code for UPMC Food-101
    (models/image_text_model.py, ViTBertMMT with num_classes == 101): CLS/CMPT
    outputs are the raw last-layer tokens, each passed through a trainable
    LayerNorm of the modality it represents (the CMPT of B goes through A's norm,
    since it stands in for A's class token), fusion = mean of the two tokens,
    L_align = nn.MSELoss over the stacked (real, estimated) token pairs, i.e. the
    mean of the two MSEs, and the proxy tokens are zero-initialised.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update (peft-style, scaling alpha/r)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 1, alpha: float = 1.0, dropout: float = 0.1):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank if rank > 0 else 0.0
        self.dropout = nn.Dropout(dropout)
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.rank > 0:
            out = out + (self.dropout(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return out


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, eps: float, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.q = LoRALinear(dim, dim, rank, alpha, dropout)
        self.k = LoRALinear(dim, dim, rank, alpha, dropout)
        self.v = LoRALinear(dim, dim, rank, alpha, dropout)
        self.o = LoRALinear(dim, dim, rank, alpha, dropout)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.ffn1 = nn.Linear(dim, ffn)
        self.ffn2 = nn.Linear(ffn, dim)
        for mod in (self.norm1, self.norm2, self.ffn1, self.ffn2):
            for p in mod.parameters():
                p.requires_grad = False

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


class Encoder(nn.Module):
    """Frozen pretrained token encoder with an optional learnable CMPT token."""

    def __init__(self, arch: dict, use_cmpt: bool, rank: int, alpha: float, dropout: float,
                 final_norm: bool = True, zero_init_cmpt: bool = False):
        super().__init__()
        d = arch["dim"]
        self.use_cmpt = use_cmpt
        self.final_norm = final_norm
        self.cls = nn.Parameter(torch.zeros(1, 1, d), requires_grad=False)
        if use_cmpt:
            init = torch.zeros(1, 1, d) if zero_init_cmpt else torch.randn(1, 1, d) * 0.02
            self.cmpt = nn.Parameter(init)
        self.blocks = nn.ModuleList(
            [Block(d, arch["heads"], arch["ffn"], arch["ln_eps"], rank, alpha, dropout) for _ in range(arch["layers"])]
        )
        self.norm_out = nn.LayerNorm(d, eps=arch["ln_eps"])
        for p in self.norm_out.parameters():
            p.requires_grad = False

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = tokens.shape[0]
        cls = self.cls.expand(bsz, -1, -1)
        if self.use_cmpt:
            x = torch.cat([self.cmpt.expand(bsz, -1, -1), cls, tokens], dim=1)
        else:
            x = torch.cat([cls, tokens], dim=1)
        for blk in self.blocks:
            x = blk(x)
        if self.final_norm:
            x = self.norm_out(x)
        if self.use_cmpt:
            return x[:, 1], x[:, 0]
        return x[:, 0], x[:, 0]

    def load_frozen(self, state: dict[str, np.ndarray], prefix: str) -> None:
        own = dict(self.named_parameters())
        mapping = {"cls": "cls", "norm_out.weight": "norm_out.weight", "norm_out.bias": "norm_out.bias"}
        for i in range(len(self.blocks)):
            for part in ("norm1", "norm2", "ffn1", "ffn2"):
                for wb in ("weight", "bias"):
                    mapping[f"blocks.{i}.{part}.{wb}"] = f"blocks.{i}.{part}.{wb}"
            for part in ("q", "k", "v", "o"):
                for wb in ("weight", "bias"):
                    mapping[f"blocks.{i}.{part}.{wb}"] = f"blocks.{i}.{part}.base.{wb}"
        for src, dst in mapping.items():
            arr = state[f"{prefix}.{src}"]
            with torch.no_grad():
                own[dst].copy_(torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)))


class CMPTModel(nn.Module):
    """Two-modality classifier. use_cmpt=False gives the paper's no-CMPT baselines,
    where a missing modality is encoded from its zero placeholder and fused as usual."""

    def __init__(self, arch: dict, n_classes: int, use_cmpt: bool = True, rank: int = 1, alpha: float = 1.0,
                 dropout: float = 0.1, head: str = "official"):
        super().__init__()
        if head not in ("paper", "official"):
            raise ValueError(f"unknown head {head}")
        self.use_cmpt = use_cmpt
        self.official = head == "official"
        enc_kw = dict(final_norm=not self.official, zero_init_cmpt=self.official)
        self.enc_a = Encoder(arch, use_cmpt, rank, alpha, dropout, **enc_kw)
        self.enc_b = Encoder(arch, use_cmpt, rank, alpha, dropout, **enc_kw)
        if self.official:
            # trainable per-modality norms (official Food-101 code: visual_norm / text_norm)
            self.norm_a = nn.LayerNorm(arch["dim"])
            self.norm_b = nn.LayerNorm(arch["dim"])
        self.head = nn.Linear(arch["dim"], n_classes)

    def tokens(self, a: torch.Tensor, b: torch.Tensor):
        """Returns (cls_a, cls_b, est_a, est_b): the class tokens and the proxies
        est_a ~ CLS_a (the CMPT of encoder B) and est_b ~ CLS_b (the CMPT of encoder A)."""
        cls_a, cmpt_a = self.enc_a(a)
        cls_b, cmpt_b = self.enc_b(b)
        est_b, est_a = cmpt_a, cmpt_b
        if self.official:
            cls_a, est_a = self.norm_a(cls_a), self.norm_a(est_a)
            cls_b, est_b = self.norm_b(cls_b), self.norm_b(est_b)
        return cls_a, cls_b, est_a, est_b

    def fuse(self, cls_a, cls_b, est_a, est_b, missing: torch.Tensor) -> torch.Tensor:
        scale = 0.5 if self.official else 1.0
        complete = (cls_a + cls_b) * scale
        if not self.use_cmpt:
            return complete
        m = missing.reshape(-1, 1)
        a_missing = (est_a + cls_b) * scale  # Eq. 5: CLS_b + CMPT_b
        b_missing = (cls_a + est_b) * scale  # Eq. 5: CLS_a + CMPT_a
        return torch.where(m == 1, a_missing, torch.where(m == 2, b_missing, complete))

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_a, cls_b, est_a, est_b = self.tokens(a, b)
        logits = self.head(self.fuse(cls_a, cls_b, est_a, est_b, missing))
        both = missing == 0
        if self.use_cmpt and bool(both.any()):
            # Eq. 4 on the complete samples of the batch; gradients reach both the proxy and the class token.
            align = F.mse_loss(est_b[both], cls_b[both]) + F.mse_loss(est_a[both], cls_a[both])
            if self.official:
                align = align * 0.5  # nn.MSELoss over the stacked pairs = mean of the two terms
        else:
            align = logits.new_zeros(())
        return logits, align

    def infer(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        cls_a, cls_b, est_a, est_b = self.tokens(a, b)
        return self.head(self.fuse(cls_a, cls_b, est_a, est_b, missing))


class InferenceWrapper(nn.Module):
    """forward(a, b, missing) -> logits; this is the exported artifact."""

    def __init__(self, model: CMPTModel):
        super().__init__()
        self.model = model

    def forward(self, a: torch.Tensor, b: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        return self.model.infer(a, b, missing)


def load_arch(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "pretrained_encoders.json").read_text())


def build_model(data_dir: Path, use_cmpt: bool = True, rank: int = 1, alpha: float = 1.0, dropout: float = 0.1,
                head: str = "official") -> CMPTModel:
    arch = load_arch(data_dir)
    model = CMPTModel(arch, arch["n_classes"], use_cmpt=use_cmpt, rank=rank, alpha=alpha, dropout=dropout, head=head)
    state = dict(np.load(Path(data_dir) / "pretrained_encoders.npz"))
    model.enc_a.load_frozen(state, "a")
    model.enc_b.load_frozen(state, "b")
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
