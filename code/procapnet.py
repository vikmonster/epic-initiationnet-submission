"""Pure-PyTorch ProCapNet (human K562 PRO-cap; Cochran et al. 2024), identical to the multimolecule/procapnet port but with no transformers/danling dependency.
input  (B, 5, 2114) one-hot A,C,G,T,N ; outputs profile logits (B, 2, 1000) [plus, minus], count logit (B, 1)  (log1p total).
per-position expected count = softmax(profile over strands AND positions) * expm1(count)."""
import torch, torch.nn as nn, torch.nn.functional as F


class ProCapNetTorch(nn.Module):
    def __init__(self, hidden=512, nlayers=8, stem_k=21, prof_k=75, prof_len=1000):
        super().__init__()
        self.stem = nn.Conv1d(5, hidden, stem_k, padding=stem_k // 2)
        self.layers = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=2 ** (i + 1), padding=2 ** (i + 1)) for i in range(nlayers)])
        self.profile = nn.Conv1d(hidden, 2, prof_k)
        self.count = nn.Linear(hidden, 1)
        self.prof_len, self.prof_k = prof_len, prof_k

    def forward(self, x):
        h = F.relu(self.stem(x))
        for conv in self.layers: h = h + F.relu(conv(h))
        need = self.prof_len + self.prof_k - 1; a = (h.shape[-1] - need) // 2
        f = h[:, :, a:a + need]
        return self.profile(f), self.count(f.mean(dim=2))

    def lograte(self, x):
        """(B,2,1000) log expected count per position and strand."""
        prof, cnt = self(x); B = prof.shape[0]
        lsm = F.log_softmax(prof.reshape(B, -1), -1).reshape(B, 2, -1)
        return lsm + torch.log(torch.expm1(cnt.clamp(min=1e-3))).unsqueeze(-1)


def load_hf_safetensors(net, path):
    from safetensors.torch import load_file
    sd = load_file(path); m = {}
    for k, v in sd.items():
        k2 = (k.replace("model.encoder.stem.conv.", "stem.").replace("model.encoder.layer.", "layers.").replace(".conv.", ".")
               .replace("profile_count_head.profile.", "profile.").replace("profile_count_head.count.", "count."))
        m[k2] = v
    print(net.load_state_dict(m)); return net


def onehot(codes):
    """(B,L) uint8 sequence codes (0-3 upper, 4-7 lower, 8 N) -> (B,5,L) float one-hot A,C,G,T,N"""
    idx = torch.where(codes >= 8, torch.full_like(codes, 4), codes % 4).long()
    return F.one_hot(idx, 5).permute(0, 2, 1).float()
