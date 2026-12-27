"""Integrated-gradient attributions of the log-rate at the window centre (the initiation base, + strand) for oriented windows from extract_windows.py.
Saves ohe (N,L,4) and hypothetical contributions (N,L,4) as .npy for modisco-lite. usage: attribute.py --ckpt C --windows W.npz --out PREFIX [--n 8000] [--steps 16] [--half 250]"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_net, code_table, encode
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--windows", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8000); ap.add_argument("--steps", type=int, default=16); ap.add_argument("--half", type=int, default=250); ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); net = build_net(ck["args"]); net.load_state_dict(ck["model"]); net.to(dev).eval()
for p in net.parameters(): p.requires_grad_(False)
codes = np.load(a.windows)["codes"][:a.n]; mid = codes.shape[1] // 2; table = code_table(dev)
ohe_all, hyp_all = [], []
for b0 in range(0, len(codes), a.batch):
    x = encode(torch.from_numpy(codes[b0:b0 + a.batch]).to(dev), table)            # (B,6,L): ACGT, lowercase flag, N flag
    base = x.clone(); base[:, :4] = 0.25                                            # baseline: uniform base composition
    g = torch.zeros_like(x[:, :4])
    for k in range(1, a.steps + 1):
        xi = (base + (x - base) * (k / a.steps)).requires_grad_(True)
        out = net(xi)[:, mid]                                                       # log-rate at the centre base
        g += torch.autograd.grad(out.sum(), xi)[0][:, :4]
    g /= a.steps
    hyp = g - g.mean(1, keepdim=True)                                              # hypothetical contribution of each base at each position
    sl = slice(mid - a.half, mid + a.half + 1)
    ohe_all.append(x[:, :4, sl].permute(0, 2, 1).cpu().numpy().astype(np.float32)); hyp_all.append(hyp[:, :, sl].permute(0, 2, 1).cpu().numpy().astype(np.float32))
    if (b0 // a.batch) % 20 == 0: print(b0, len(codes), flush=True)
np.save(a.out + "_ohe.npy", np.concatenate(ohe_all)); np.save(a.out + "_hyp.npy", np.concatenate(hyp_all)); print("saved", a.out, flush=True)
