from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer with trainable low-rank adapter."""

    def __init__(self, in_features: int, out_features: int, rank: int = 1, dropout: float = 0.1):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        for param in self.base.parameters():
            param.requires_grad = False
        self.rank = rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adapted = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return self.base(x) + adapted


class FrozenLoRABlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, rank: int = 1, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.q = LoRALinear(dim, dim, rank, dropout)
        self.k = LoRALinear(dim, dim, rank, dropout)
        self.v = LoRALinear(dim, dim, rank, dropout)
        self.o = LoRALinear(dim, dim, rank, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        for param in self.ffn.parameters():
            param.requires_grad = False
        for param in self.norm1.parameters():
            param.requires_grad = False
        for param in self.norm2.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        q = self.q(h).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.o(out)
        return x + self.ffn(self.norm2(x))


class ModalityEncoder(nn.Module):
    def __init__(self, dim: int, layers: int = 2, rank: int = 1):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim), requires_grad=False)
        self.cmpt = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cmpt, std=0.02)
        self.blocks = nn.ModuleList([FrozenLoRABlock(dim, rank=rank) for _ in range(layers)])

    def forward(self, tokens: torch.Tensor, enable_cmpt: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = tokens.shape[0]
        cls = self.cls.expand(bsz, -1, -1)
        if enable_cmpt:
            cmpt = self.cmpt.expand(bsz, -1, -1)
            x = torch.cat([cmpt, cls, tokens], dim=1)
        else:
            x = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        if enable_cmpt:
            return x[:, 1], x[:, 0]
        zeros = torch.zeros_like(x[:, 0])
        return x[:, 0], zeros


class CMPTClassifier(nn.Module):
    """Two-modality CMPT model with paper-style gating and additive fusion."""

    def __init__(self, dim: int, n_classes: int, rank: int = 1, enable_cmpt: bool = True):
        super().__init__()
        self.enable_cmpt = enable_cmpt
        self.mod_a = ModalityEncoder(dim, rank=rank)
        self.mod_b = ModalityEncoder(dim, rank=rank)
        self.classifier = nn.Linear(dim, n_classes)

    def forward(
        self,
        mod_a: torch.Tensor,
        mod_b: torch.Tensor,
        missing: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cls_a, cmpt_a = self.mod_a(mod_a, self.enable_cmpt)
        cls_b, cmpt_b = self.mod_b(mod_b, self.enable_cmpt)

        both = missing == 0
        a_missing = missing == 1
        b_missing = missing == 2
        fused = torch.zeros_like(cls_a)
        fused[both] = cls_a[both] + cls_b[both]
        if self.enable_cmpt:
            fused[a_missing] = cls_b[a_missing] + cmpt_b[a_missing]
            fused[b_missing] = cls_a[b_missing] + cmpt_a[b_missing]
        else:
            fused[a_missing] = cls_b[a_missing]
            fused[b_missing] = cls_a[b_missing]
        logits = self.classifier(fused)
        complete = missing == 0
        if self.enable_cmpt and complete.any():
            align = F.mse_loss(cmpt_a[complete], cls_b[complete]) + F.mse_loss(cmpt_b[complete], cls_a[complete])
        else:
            align = logits.new_zeros(())
        return logits, align, {"cls_a": cls_a, "cls_b": cls_b, "cmpt_a": cmpt_a, "cmpt_b": cmpt_b}


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable
