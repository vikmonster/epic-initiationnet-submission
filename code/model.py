"""Base-resolution, reverse-complement-equivariant initiation model.

Input : (B, 6, L) = one-hot ACGT + lowercase flag + N flag
Output: (B, L) log-rate for the PLUS strand only.

Minus-strand predictions come from running the same model on the reverse complement and
reversing the output, so the two strands are handled by one set of weights and the model is
exactly RC-equivariant by construction.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch, k=5, d=1, drop=0.0):
        super().__init__()
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()
        self.c1 = nn.Conv1d(ch, ch, k, padding=d * (k // 2), dilation=d)
        self.n1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=d * (k // 2), dilation=d)
        self.n2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)


class MultiStem(nn.Module):
    def __init__(self, in_ch, ch, ks):
        super().__init__(); per = [ch // len(ks)] * len(ks); per[0] += ch - sum(per)
        self.convs = nn.ModuleList([nn.Conv1d(in_ch, c, k, padding=k // 2) for c, k in zip(per, ks)])
        self.bn = nn.BatchNorm1d(ch); self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(torch.cat([c(x) for c in self.convs], 1)))


class InitiationNet(nn.Module):
    """Base-resolution local branch + strided multi-scale tower, upsampled and fused."""

    def __init__(self, ch_local=64, tower=(96, 128, 160, 192), stride=4, in_ch=6,
                 drop=0.0, droppath=0.0, seqhead=False, rezero=False, head_blocks=0, disp_head=False, depth=2, recur=0, recur_kind="lstm", aux_head=False, aux_n=0, stem_k=(11,)):
        """Extra options (all default off = the original network, identical state_dict):
        drop: channel dropout inside residual blocks and before the head.
        droppath: per-sample probability of dropping a whole tower level's contribution (stochastic depth).
        seqhead: the head also sees the raw one-hot sequence and the stem features (pass-through into the head).
        rezero: learnable per-level gate (init 0) on each tower contribution (the net starts local-only).
        head_blocks: number of extra residual blocks in the head (heavier head).
        recur: put a residual bidirectional LSTM/GRU (recur_kind) on the last `recur` tower levels (stride^k downsampled, so cheap; long-range order the convs lack)."""
        super().__init__()
        self.stride = stride; self.droppath = droppath; self.seqhead = seqhead; self.rezero = rezero
        self.disp_head = disp_head; self.return_disp = False; self.n_aux = aux_n if aux_n else (1 if aux_head else 0); self.aux_head = self.n_aux > 0; self.return_aux = False
        sk = tuple(stem_k) if not isinstance(stem_k, int) else (stem_k,)
        if len(sk) == 1:
            self.stem = nn.Sequential(nn.Conv1d(in_ch, ch_local, sk[0], padding=sk[0] // 2), nn.BatchNorm1d(ch_local), nn.GELU())
        else:                                                    # IBIS-style multi-kernel first layer: parallel convs of different widths, concatenated
            self.stem = MultiStem(in_ch, ch_local, sk)
        self.local = nn.Sequential(ResBlock(ch_local, 5, 1, drop), ResBlock(ch_local, 5, 2, drop))
        downs, blocks, ups = [], [], []
        prev = ch_local
        for c in tower:
            downs.append(nn.Sequential(nn.Conv1d(prev, c, 2 * stride + 1, stride=stride,
                                                 padding=stride), nn.BatchNorm1d(c), nn.GELU()))
            blocks.append(nn.Sequential(*[ResBlock(c, 5, (1, 3)[i % 2], drop) for i in range(depth)]))
            ups.append(nn.Conv1d(c, ch_local, 1))
            prev = c
        self.downs = nn.ModuleList(downs)
        self.blocks = nn.ModuleList(blocks)
        self.ups = nn.ModuleList(ups)
        self.recur_n = recur; self.recurs = nn.ModuleDict()
        for i, c in enumerate(tower):
            if i >= len(tower) - recur:
                rnn = (nn.LSTM if recur_kind == "lstm" else nn.GRU)(c, c // 2, batch_first=True, bidirectional=True)
                self.recurs[str(i)] = rnn
        if rezero:
            self.gates = nn.Parameter(torch.zeros(len(tower)))
        hin = ch_local + (ch_local + in_ch if seqhead else 0)
        layers = [nn.Dropout1d(drop)] if drop > 0 else []
        layers += [nn.Conv1d(hin, ch_local, 5 if seqhead else 1, padding=2 if seqhead else 0), nn.GELU()]
        layers += [ResBlock(ch_local, 5, 1, drop) for _ in range(head_blocks)]
        layers += [nn.Conv1d(ch_local, 2 if disp_head else 1 + self.n_aux, 1)]
        self.head = nn.Sequential(*layers)
        nn.init.constant_(self.head[-1].bias[0:1], -8.0)
        if disp_head: nn.init.constant_(self.head[-1].bias[1:2], float(np.log(0.1)))
        if self.n_aux: nn.init.constant_(self.head[-1].bias[1:1 + self.n_aux], -8.0)      # extra channels = auxiliary heads (training only)

    def forward(self, x):
        L = x.shape[-1]
        h = self.stem(x)
        h = self.local(h)
        stem_h = h; fused = h
        z = h
        for i, (down, blk, up) in enumerate(zip(self.downs, self.blocks, self.ups)):
            z = blk(down(z))
            if str(i) in self.recurs:
                r, _ = self.recurs[str(i)](z.transpose(1, 2)); z = z + r.transpose(1, 2)
            c = F.interpolate(up(z), size=L, mode="linear", align_corners=False)
            if self.rezero: c = c * self.gates[i]
            if self.training and self.droppath > 0:
                c = c * (torch.rand(c.shape[0], 1, 1, device=c.device) >= self.droppath).to(c.dtype) / (1 - self.droppath)
            fused = fused + c
        if self.seqhead: fused = torch.cat([fused, stem_h, x], 1)
        o = self.head(fused)
        if self.aux_head: return o if self.return_aux else o[:, 0]
        if self.disp_head:
            return o if self.return_disp else o[:, 0]          # (B,2,L) [log-rate, log-dispersion] in training, (B,L) log-rate otherwise
        return o.squeeze(1)


ARCH_KEYS = ("drop", "droppath", "seqhead", "rezero", "head_blocks", "disp_head", "depth", "recur", "recur_kind", "aux_head", "aux_n", "stem_k")


def build_net(a):
    """Build InitiationNet from a (checkpoint or argparse) args dict; old checkpoints lack the new keys."""
    a = dict(a)
    return InitiationNet(ch_local=a["ch_local"], tower=tuple(a["tower"]),
                         **{k: a[k] for k in ARCH_KEYS if k in a})


# code -> channel encoding, built once as a lookup table (9 codes x 6 channels)
def code_table(device):
    t = torch.zeros(9, 6, device=device)
    for c in range(4):
        t[c, c] = 1.0
        t[c + 4, c] = 1.0
        t[c + 4, 4] = 1.0          # lowercase flag
    t[8, 5] = 1.0                  # N flag
    return t


def encode(codes, table):
    """(B, L) uint8 codes -> (B, 6, L) float"""
    return table[codes.long()].permute(0, 2, 1)


RC_PERM = torch.tensor([3, 2, 1, 0, 4, 5])


def rc(x):
    """Reverse-complement a (B, 6, L) encoded batch."""
    return x[:, RC_PERM.to(x.device), :].flip(-1)


def poisson_loss(log_rate, counts, mask):
    """Poisson NLL (up to a constant), averaged over masked positions.

    Computed in float32 on purpose: single positions carry counts up to ~7.7e5, so the fitted
    log-rate must reach ~13.6, and exp() of anything above 11.09 overflows float16. Running
    this under autocast in half precision yields inf, which the GradScaler turns into silently
    skipped steps.
    """
    lam = log_rate.float().clamp(-20, 15)
    ll = counts.float() * lam - torch.exp(lam)
    return -(ll * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def nb_loss(log_rate, counts, mask, log_phi):
    """Negative-binomial NLL (up to a y-only constant) with a global learnable dispersion phi=exp(log_phi) (phi->0 is the Poisson loss).
    Variance = lam + phi*lam^2, so single huge counts no longer dominate the gradient. Float32 on purpose (see poisson_loss)."""
    lam = log_rate.float().clamp(-20, 15); y = counts.float(); phi = torch.exp(log_phi.clamp(-8, 3)); r = 1.0 / phi
    ll = (torch.lgamma(y + r) - torch.lgamma(r) + y * (torch.log(phi * torch.exp(lam) + 1e-30) - torch.log1p(phi * torch.exp(lam))) - r * torch.log1p(phi * torch.exp(lam)))
    return -(ll * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def presence_bce(log_rate, counts, mask, log_phi, pos_w=1.0):
    """Binary cross-entropy on P(count>0) implied by the NB (P0 = (1+phi*lam)^(-1/phi)): an explicit detection objective (AUPRC proxy)."""
    lam = torch.exp(log_rate.float().clamp(-20, 15)); phi = torch.exp(log_phi.clamp(-8, 3))
    log_p0 = -torch.log1p(phi * lam) / phi                       # log P(y=0)
    log_p1 = torch.log(-torch.expm1(log_p0).clamp(max=-1e-12))   # log P(y>0)
    pos = (counts > 0).float()
    ll = pos_w * pos * log_p1 + (1 - pos) * log_p0
    return -(ll * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def multinomial_loss(lr_plus, lr_minus, t_plus, t_minus, mask):
    """ProCapNet-style profile loss: counts of a window multinomially distributed over all positions of BOTH strands (softmax of the log-rates).
    Learns the within-window ranking/shape independent of scale; windows without counts are skipped; each window weighted by its count total (capped)."""
    lg = torch.cat([lr_plus.float(), lr_minus.float()], -1); y = torch.cat([t_plus, t_minus], -1).float(); mk = torch.cat([mask, mask], -1).float()
    lg = lg.masked_fill(mk == 0, -1e4); lp = torch.log_softmax(lg, -1)
    tot = (y * mk).sum(-1); nll = -(y * mk * lp).sum(-1)
    w = (tot > 0).float(); return (nll * w / tot.clamp(min=1.0)).sum() / w.sum().clamp(min=1.0)
