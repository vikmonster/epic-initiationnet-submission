"""Per-contig held-out AUPRC / Spearman-on-positives with contig GC, soft-masked (repeat) fraction, positive rate.
usage: analyze_contigs.py --ckpt C [C2 ...] --asm A --contigs c1 c2 ... --out F.tsv   (ensemble = mean log-rate over ckpts)"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
from predict import predict_subset
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--asm", required=True)
ap.add_argument("--contigs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--neg-sub", type=float, default=0.02); ap.add_argument("--length", type=int, default=8192); ap.add_argument("--crop", type=int, default=512); ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]
idx = pd.read_csv(f"{ed.SPARSE}/{a.asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"])
cnt = pd.Series(idx.n.values, index=idx.idx.values)
rng = np.random.default_rng(0); rows = []
for name in a.contigs:
    preds = [predict_subset(ck, a.asm, "train", length=a.length, crop=a.crop, batch=a.batch, contigs=[name])[0] for ck in a.ckpt]
    sel = np.flatnonzero(w["contig"] == name)
    # build per-position score/label over the whitelisted intervals of this contig
    sc = []; gc = at = low = n = 0
    c = A.meta["contigs"][name]
    for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
        L = e - s; seq = np.asarray(A.seq[c["off"] + s:c["off"] + e])
        gc += int(np.isin(seq, [1, 2, 5, 6]).sum()); at += int(np.isin(seq, [0, 3, 4, 7]).sum()); low += int((seq >= 4).sum() - (seq == 8).sum()); n += L
        for blk in (0, total):
            x = np.mean([p[blk + o:blk + o + L] for p in preds], 0)
            sc.append(x)
    # labels: gather counts for each interval/strand
    ys = []
    for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
        L = e - s
        for blk in (0, total):
            y = np.zeros(L, np.float32); ii = cnt.index.values; m = (ii >= blk + o) & (ii < blk + o + L)
            y[ii[m] - (blk + o)] = cnt.values[m]; ys.append(y)
    x = np.concatenate(sc); y = np.concatenate(ys); pos = y > 0
    keep = pos | (rng.random(len(y)) < a.neg_sub); wt = np.where(pos, 1.0, 1.0 / a.neg_sub)[keep]
    ap_ = average_precision_score(pos[keep], x[keep], sample_weight=wt)
    sp = spearmanr(x[pos], y[pos]).correlation if pos.sum() > 2 else np.nan
    rows.append(dict(contig=name, bp=n, pos=int(pos.sum()), pos_rate=pos.mean(), gc=gc / max(gc + at, 1), softmask=low / max(n, 1), auprc=ap_, spearman_pos=sp, auprc_over_rate=ap_ / max(pos.mean(), 1e-9)))
    print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
