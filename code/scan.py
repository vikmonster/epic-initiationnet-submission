#!/usr/bin/env python3
"""Stand-alone sequence scanner for the EPIC InitiationNet models.

Scores every position of any DNA sequence (plain or gzipped FASTA) on both strands with an ensemble of trained models.
Needs only PyTorch + NumPy and model.py (this folder). No challenge data, no template files.

Per contig and strand the score is the ensemble mean of the members' predicted log-rates (log of the expected csRNA 5'-end read count per position).
A member whose value exceeds --ood-thresh (default 12; real sites never exceed ~11) is ignored within +-ood-dilate positions of that value and the
remaining members fill in (all members broken -> -15). Positions that are N are set to the minimum.

Outputs (--out PREFIX):
  PREFIX.npz         arrays '<contig>|+' and '<contig>|-' (float32 log-rate, genome coordinates, index = 0-based base position)
  PREFIX.levels.txt.gz  (with --levels) one value per line in [0,1], 5 decimals = rank^-alpha of the ensemble log-rate over ALL non-N positions of
                     the whole input (plus strand of every contig in FASTA order, then the minus strand of every contig); N -> 0.
  PREFIX.bedgraph.gz (with --bedgraph) contig, start, end, strand, log-rate for positions with log-rate above --bedgraph-min.

Example:
  python scan.py --fasta genome.fa.gz --models m1/ckpt.pt m2/ckpt.pt --out scores --levels
"""
import argparse, gzip, io, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_net, code_table, encode, rc

CODE = np.full(256, 8, np.uint8)                       # 0-3 upper ACGT, 4-7 lower acgt, 8 = N/other (same coding as the training pipeline)
for i, ch in enumerate("ACGT"): CODE[ord(ch)] = i; CODE[ord(ch.lower())] = i + 4


def read_fasta(path):
    op = gzip.open if str(path).endswith(".gz") else open
    name, parts = None, []
    with op(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None: yield name, CODE[np.frombuffer("".join(parts).encode(), np.uint8)]
                name, parts = line[1:].split()[0], []
            else: parts.append(line.strip())
    if name is not None: yield name, CODE[np.frombuffer("".join(parts).encode(), np.uint8)]


@torch.no_grad()
def score_contig(nets, seq, dev, length=8192, crop=512, batch=16, amp=True):
    """seq: uint8 codes. Returns float32 array (M, 2, L): member x strand ('+','-') log-rates."""
    L = len(seq); out = np.zeros((len(nets), 2, L), np.float32); step = length - 2 * crop
    table = code_table(dev); starts = list(range(-crop, L - crop, step))
    use_amp = amp and dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    for b0 in range(0, len(starts), batch):
        chunk = starts[b0:b0 + batch]; buf = np.full((len(chunk), length), 8, np.uint8)
        for i, s in enumerate(chunk):
            lo, hi = max(s, 0), min(s + length, L)
            buf[i, lo - s:hi - s] = seq[lo:hi]
        x = encode(torch.from_numpy(buf).to(dev), table)
        for m, net in enumerate(nets):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                lp = net(x).float(); lm = net(rc(x)).flip(-1).float()      # + strand = net(x); - strand = net(reverse complement), flipped back
            lp = lp[:, crop:length - crop].cpu().numpy(); lm = lm[:, crop:length - crop].cpu().numpy()
            for i, s in enumerate(chunk):
                a0 = s + crop; lo = max(a0, 0); e0 = min(a0 + step, L)
                if e0 <= lo: continue
                out[m, 0, lo:e0] = lp[i, lo - a0:e0 - a0]; out[m, 1, lo:e0] = lm[i, lo - a0:e0 - a0]
    return out


def ensemble(member_scores, thresh, dilate):
    """mean of member log-rates with local suppression of broken (> thresh) members. member_scores: (M, 2, L)."""
    M, S, L = member_scores.shape; res = np.empty((S, L), np.float32)
    for s in range(S):
        x = member_scores[:, s]; tot = np.zeros(L, np.float32); cnt = np.zeros(L, np.int16)
        for m in range(M):
            v = x[m]; bad = v > thresh
            if bad.any() and dilate > 0:
                cs = np.concatenate([[0], np.cumsum(bad, dtype=np.int32)]); idx = np.arange(L)
                bad = (cs[np.minimum(idx + dilate + 1, L)] - cs[np.maximum(idx - dilate, 0)]) > 0
            tot += np.where(bad, 0.0, v); cnt += ~bad
        res[s] = np.where(cnt > 0, tot / np.maximum(cnt, 1), -15.0)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True); ap.add_argument("--models", nargs="+", required=True, help="ckpt.pt files (the ensemble)")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="auto"); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length", type=int, default=8192); ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--ood-thresh", type=float, default=12.0); ap.add_argument("--ood-dilate", type=int, default=1000)
    ap.add_argument("--levels", action="store_true", help="also write the rank^-alpha levels file"); ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--bedgraph", action="store_true"); ap.add_argument("--bedgraph-min", type=float, default=-4.0)
    a = ap.parse_args()
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    nets = []
    for p in a.models:
        ck = torch.load(p, map_location="cpu", weights_only=False); net = build_net(ck["args"]); net.load_state_dict(ck["model"]); nets.append(net.to(dev).eval())
    print(f"{len(nets)} model(s) on {dev}", flush=True)
    names, plus, minus, nmask = [], [], [], []
    for name, seq in read_fasta(a.fasta):
        ms = score_contig(nets, seq, dev, a.length, a.crop, a.batch); sc = ensemble(ms, a.ood_thresh, a.ood_dilate); n = seq == 8
        sc[:, n] = sc.min() if n.any() else sc[:, n]
        names.append(name); plus.append(sc[0]); minus.append(sc[1]); nmask.append(n); print("scored", name, len(seq), flush=True)
    np.savez_compressed(a.out + ".npz", **{f"{n}|+": p for n, p in zip(names, plus)}, **{f"{n}|-": m for n, m in zip(names, minus)})
    if a.levels:
        arrays = plus + minus; masks = nmask + nmask; allv = np.concatenate(arrays); allm = np.concatenate(masks)
        x = np.where(allm, -np.inf, allv); order = np.argsort(-x, kind="stable"); r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
        lev = np.where(allm, 0.0, np.rint(np.exp(-a.alpha * np.log(r)) * 1e5) / 1e5)
        with gzip.open(a.out + ".levels.txt.gz", "wt") as f:
            for v in lev: f.write(f"{v:.5f}\n")
    if a.bedgraph:
        with gzip.open(a.out + ".bedgraph.gz", "wt") as f:
            for n, p, m in zip(names, plus, minus):
                for strand, v in (("+", p), ("-", m)):
                    for i in np.flatnonzero(v > a.bedgraph_min): f.write(f"{n}\t{i}\t{i + 1}\t{strand}\t{v[i]:.4f}\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
