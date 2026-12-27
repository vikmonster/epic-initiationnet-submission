"""Shift-averaging TTA test on held-out contigs for ONE model: AUPRC/Spearman at shift 0 vs the mean log-rate over shifts. usage: tta_test.py --asm A --contigs c.. --ckpt C --shifts 0 1 2 3"""
import argparse, os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
from predict import predict_subset
ap = argparse.ArgumentParser(); ap.add_argument("--asm", required=True); ap.add_argument("--contigs", nargs="+", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--shifts", type=int, nargs="+", default=[0, 1, 2, 3]); ap.add_argument("--out", required=True)
a = ap.parse_args(); A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]
sp = pd.read_csv(f"{ed.SPARSE}/{a.asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"]); ii = sp.idx.values; nn = sp.n.values
rng = np.random.default_rng(0); cols = {s: [] for s in a.shifts}; ys = []
for name in a.contigs:
    sel = np.flatnonzero(w["contig"] == name)
    for s_ in a.shifts:
        p = predict_subset(a.ckpt, a.asm, "train", contigs=[name], shift=s_)[0]
        for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
            for blk in (0, total): cols[s_].append(p[blk + o:blk + o + (e - s)].astype(np.float32))
        del p
    for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
        L = e - s
        for blk in (0, total):
            y = np.zeros(L, np.float32); m = (ii >= blk + o) & (ii < blk + o + L); y[ii[m] - (blk + o)] = nn[m]; ys.append(y)
    print("contig", name, flush=True)
P = {s: np.concatenate(c) for s, c in cols.items()}; y = np.concatenate(ys); N = len(y); pos = y > 0; keep = pos | (rng.random(N) < 0.02); wt = np.where(pos, 1.0, 50.0)[keep]
def levels(s):
    o = np.argsort(-s, kind="stable"); r = np.empty(N); r[o] = np.arange(1, N + 1); return np.exp(-0.7 * np.log(r))
def sc(s):
    lv = levels(s); return dict(auprc=float(average_precision_score(pos[keep], lv[keep], sample_weight=wt)), spearman=float(spearmanr(lv[pos], y[pos]).correlation))
res = {f"shift{s}": sc(P[s]) for s in a.shifts}
for k in (2, 4):
    if len(a.shifts) >= k: res[f"mean of first {k} shifts"] = sc(np.mean([P[s] for s in a.shifts[:k]], 0))
for k, v in res.items(): print(k, v, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
