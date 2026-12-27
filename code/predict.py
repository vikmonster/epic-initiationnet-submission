"""Run a trained model over whitelist positions of one subset, in template order.

Each whitelist contig is tiled with overlapping windows; only the central crop of each window
is kept, so every scored base sees the full receptive field. Plus and minus strands come from
the same RC-equivariant forward pass.
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
from model import build_net, InitiationNet, code_table, encode, rc


@torch.no_grad()
def predict_subset(ckpt_path, asm, sub, length=8192, crop=512, batch=16, device="cuda",
                   contigs=None, shift=0):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    net = build_net(a).to(device).eval()
    net.load_state_dict(ck["model"])
    table = code_table(device)
    A = ed.Assembly(asm)
    w = A.wl(sub)
    total = w["total"]
    out = np.zeros(2 * total, dtype=np.float32)
    step = length - 2 * crop
    names = np.unique(w["contig"]) if contigs is None else np.array(contigs)
    for name in names:
        c = A.meta["contigs"][name]
        off, ln = c["off"], c["len"]
        pred = np.zeros((2, ln), dtype=np.float32)
        starts = list(range(-crop - shift, ln - crop, step))      # shift != 0 moves the tiling phase (shift-averaging TTA: the strided tower is not shift-invariant)
        for b0 in range(0, len(starts), batch):
            chunk = starts[b0:b0 + batch]
            buf = np.zeros((len(chunk), length), dtype=np.uint8)
            for i, s in enumerate(chunk):
                lo, hi = max(s, 0), min(s + length, ln)
                buf[i, lo - s:hi - s] = A.seq[off + lo:off + hi]
                if lo > s:
                    buf[i, :lo - s] = 8
                if hi < s + length:
                    buf[i, hi - s:] = 8
            codes = torch.from_numpy(buf).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = encode(codes, table)
                lp = net(x).float()
                lm = net(rc(x)).flip(-1).float()
            lp = lp[:, crop:length - crop].cpu().numpy()
            lm = lm[:, crop:length - crop].cpu().numpy()
            for i, s in enumerate(chunk):
                a0 = s + crop
                e0 = min(a0 + step, ln)
                lo = max(a0, 0)                      # shifted tilings start before position 0
                if e0 <= lo:
                    continue
                pred[0, lo:e0] = lp[i, lo - a0:e0 - a0]
                pred[1, lo:e0] = lm[i, lo - a0:e0 - a0]
        sel = w["contig"] == name
        for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
            out[o:o + (e - s)] = pred[0, s:e]
            out[total + o:total + o + (e - s)] = pred[1, s:e]
    return out, A


def n_mask(A, sub):
    """True where the base is N (guaranteed negatives)."""
    w = A.wl(sub)
    total = w["total"]
    m = np.zeros(2 * total, dtype=bool)
    for name in np.unique(w["contig"]):
        c = A.meta["contigs"][name]
        sel = w["contig"] == name
        for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
            v = np.asarray(A.seq[c["off"] + s:c["off"] + e]) == 8
            m[o:o + (e - s)] = v
            m[total + o:total + o + (e - s)] = v
    return m


def calibrate(lograte, nmask=None, scale=100_000):
    """Monotone rank -> [0,1] map that spends the 5-decimal levels on the high tail."""
    x = lograte.astype(np.float64).copy()
    if nmask is not None:
        x[nmask] = -np.inf
    order = np.argsort(-x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    s = 1.0 - np.log(ranks) / np.log(len(x) + 1.0)
    s = np.clip(s, 0.0, 1.0)
    if nmask is not None:
        s[nmask] = 0.0
    return np.rint(s * scale) / scale


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--sub", default="test")
    ap.add_argument("--length", type=int, default=8192)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pred, A = predict_subset(args.ckpt, args.asm, args.sub, args.length, args.crop, args.batch)
    np.save(args.out, pred)
    print("saved", args.out, pred.shape, flush=True)
