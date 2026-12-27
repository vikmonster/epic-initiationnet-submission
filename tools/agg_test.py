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
X = np.concatenate(cols, 1); y = np.concatenate(ys); del cols, ys
pos = y > 0; keep = pos | (rng.random(len(y)) < a.neg_sub); wt = np.where(pos, 1.0, 1.0 / a.neg_sub)[keep]
print("positions", X.shape, "positives", int(pos.sum()), flush=True)
def levels(s):                                   # rank^-alpha over ALL positions, as in the submission builder
    order = np.argsort(-s, kind="stable"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1); return np.exp(-a.alpha * np.log(r))
aggs = {
 "mean_lograte": lambda X: X.mean(0),
 "median": lambda X: np.median(X, 0),
 "trimmed_mean(drop 2 hi/2 lo)": lambda X: np.sort(X, 0)[2:-2].mean(0),
 "mean_rate": lambda X: np.log(np.exp(np.clip(X, -30, 12)).mean(0)),
 "mean_clip6": lambda X: np.minimum(X, 6).mean(0),
 "rank_mean": lambda X: np.mean([rankdata(r) for r in X], 0),
 "max": lambda X: X.max(0),
 "mean+0.5*std": lambda X: X.mean(0) + 0.5 * X.std(0),
 "mean-0.5*std": lambda X: X.mean(0) - 0.5 * X.std(0),
}
res = {}
for k, f in aggs.items():
    s = f(X); lv = levels(s)
    res[k] = dict(auprc=float(average_precision_score(pos[keep], lv[keep], sample_weight=wt)), spearman=float(spearmanr(lv[pos], y[pos]).correlation))
    print(k, res[k], flush=True)
for j in range(min(M, 3)):                       # single members for reference
    lv = levels(X[j]); res[f"single_{j}"] = dict(auprc=float(average_precision_score(pos[keep], lv[keep], sample_weight=wt)), spearman=float(spearmanr(lv[pos], y[pos]).correlation))
json.dump(res, open(a.out, "w"), indent=1)
