"""Probe: CMPT without proxy tokens. The missing modality's class token is imputed
from the available modality's class token by a learned linear map (one per
direction, zero-initialised), after the frozen LoRA-adapted encoders. Everything
else is the reference: same encoders, LoRA, trainable norms, head, gating and
fusion, the same alignment loss (Eq. 4) on complete samples with lambda 0.2,
modality dropout, optimiser and schedule (method/cmpt_repro/train.py)."""
import numpy as np
from pathlib import Path
from torch import nn
import method.cmpt_repro.model as M
import method.cmpt_repro.train as T


class ImputeModel(M.CMPTModel):
    def __init__(self, arch, n_classes, **kw):
        super().__init__(arch, n_classes, use_cmpt=False, **kw)
        d = arch["dim"]
        self.imp_a = nn.Linear(d, d)   # estimates CLS_a from CLS_b
        self.imp_b = nn.Linear(d, d)   # estimates CLS_b from CLS_a
        for lin in (self.imp_a, self.imp_b):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self.use_cmpt = True           # gating + alignment loss as in the reference

    def tokens(self, a, b):
        cls_a, _ = self.enc_a(a)
        cls_b, _ = self.enc_b(b)
        est_a, est_b = self.imp_a(cls_b), self.imp_b(cls_a)
        if self.official:
            cls_a, est_a = self.norm_a(cls_a), self.norm_a(est_a)
            cls_b, est_b = self.norm_b(cls_b), self.norm_b(est_b)
        return cls_a, cls_b, est_a, est_b


def build_probe(data_dir, use_cmpt=True, rank=1, alpha=1.0, dropout=0.1, head="official"):
    arch = M.load_arch(data_dir)
    model = ImputeModel(arch, arch["n_classes"], rank=rank, alpha=alpha, dropout=dropout, head=head)
    state = dict(np.load(Path(data_dir) / "pretrained_encoders.npz"))
    model.enc_a.load_frozen(state, "a")
    model.enc_b.load_frozen(state, "b")
    return model


T.build_model = build_probe

if __name__ == "__main__":
    T.main()
