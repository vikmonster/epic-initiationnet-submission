"""Second-stage post-processing of ensemble scores on held-out contigs (neighbour suppression / local contrast). usage: postproc_test.py ens.npz out.json"""
import sys, json, numpy as np
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr
z = np.load(sys.argv[1]); s0 = z["mean"].astype(np.float32); y = z["y"]; seglen = z["seglen"]
seg = np.repeat(np.arange(len(seglen), dtype=np.int32), seglen); N = len(s0); pos = y > 0
rng = np.random.default_rng(0); keep = pos | (rng.random(N) < 0.02); wt = np.where(pos, 1.0, 50.0)[keep]
def levels(s, alpha=0.7):
    o = np.argsort(-s, kind="stable"); r = np.empty(N); r[o] = np.arange(1, N + 1); return np.exp(-alpha * np.log(r))
def score(s):
    lv = levels(s); return dict(auprc=float(average_precision_score(pos[keep], lv[keep], sample_weight=wt)), spearman=float(spearmanr(lv[pos], y[pos]).correlation))
def nbmax(s, w):                                        # max over the w neighbours on each side, within a segment
    m = np.full(N, -1e9, np.float32)
    for d in range(1, w + 1):
        a = np.full(N, -1e9, np.float32); a[d:] = s[:-d]; a[d:][seg[d:] != seg[:-d]] = -1e9; m = np.maximum(m, a)
        b = np.full(N, -1e9, np.float32); b[:-d] = s[d:]; b[:-d][seg[:-d] != seg[d:]] = -1e9; m = np.maximum(m, b)
    return m
def nbmean(s, w):
    c = np.zeros(N, np.float32); n = np.zeros(N, np.float32)
    for d in list(range(-w, 0)) + list(range(1, w + 1)):
        a = np.zeros(N, np.float32); ok = np.zeros(N, bool)
        if d > 0: a[d:] = s[:-d]; ok[d:] = seg[d:] == seg[:-d]
        else: a[:d] = s[-d:]; ok[:d] = seg[:d] == seg[-d:]
        c += np.where(ok, a, 0); n += ok
    return c / np.maximum(n, 1)
res = {"baseline": score(s0)}; print("baseline", res["baseline"], flush=True)
for w in (2, 5, 10):
    m = nbmax(s0, w)
    for lam in (0.1, 0.25, 0.5):
        k = f"nms w{w} lam{lam}"; res[k] = score(s0 - lam * np.maximum(m - s0, -50) * 0 - lam * m)  # s - lam * neighbour max
        print(k, res[k], flush=True)
    for lam in (0.1, 0.25):
        k = f"peakboost w{w} lam{lam}"; res[k] = score(s0 + lam * np.clip(s0 - m, -3, 3)); print(k, res[k], flush=True)   # reward being above the best neighbour
    mu = nbmean(s0, w)
    for lam in (0.25, 0.5):
        k = f"contrast w{w} lam{lam}"; res[k] = score(s0 + lam * (s0 - mu)); print(k, res[k], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
