"""Ensemble-aggregation experiment on held-out contigs: per-member log-rates -> aggregators -> rank^-alpha levels -> AUPRC (negatives sub-sampled, weighted) and Spearman on positives.
usage: agg_test.py --asm A --contigs c1 c2 .. --ckpts ... --out F.json"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
from predict import predict_subset
ap = argparse.ArgumentParser(); ap.add_argument("--asm", required=True); ap.add_argument("--contigs", nargs="+", required=True)
ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--alpha", type=float, default=0.7); ap.add_argument("--neg-sub", type=float, default=0.02)
a = ap.parse_args()
A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]
sp = pd.read_csv(f"{ed.SPARSE}/{a.asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"]); ii = sp.idx.values; nn = sp.n.values
M = len(a.ckpts); rng = np.random.default_rng(0); cols = []; ys = []
for ci, name in enumerate(a.contigs):
    sel = np.flatnonzero(w["contig"] == name); preds = [predict_subset(ck, a.asm, "train", contigs=[name])[0] for ck in a.ckpts]
    for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
        L = e - s
        for blk in (0, total):
            y = np.zeros(L, np.float32); m = (ii >= blk + o) & (ii < blk + o + L); y[ii[m] - (blk + o)] = nn[m]
            cols.append(np.stack([p[blk + o:blk + o + L] for p in preds]).astype(np.float32)); ys.append(y)
    del preds; print("contig", name, flush=True)
X = np.concatenate(cols, 1); y = np.concatenate(ys); seglen = np.array([c.shape[1] for c in cols])
np.savez(a.out, mean=X.mean(0).astype(np.float32), y=y.astype(np.float32), seglen=seglen); print("saved", a.out, X.shape, flush=True)
