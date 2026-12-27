"""Mine hard negatives: run a trained model over TRAIN contigs (never held-out ones), keep the top-scoring local maxima that have no observed
count within +-W on either strand. Output: npy of global-coordinate window centres (see train2.py --hardneg).
usage: mine_hardneg.py --ckpt C --asm A --val-contigs ... --out F.npy [--max-bp 800e6] [--per-mb 40] [--ctg-limit N]"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
from predict import predict_subset

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--asm", required=True)
ap.add_argument("--val-contigs", nargs="*", default=[]); ap.add_argument("--out", required=True)
ap.add_argument("--max-bp", type=float, default=800e6); ap.add_argument("--per-mb", type=float, default=40.0); ap.add_argument("--w", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]
import pandas as pd
idx = pd.read_csv(f"{ed.SPARSE}/{a.asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"], usecols=[0]).idx.values.astype(np.int64)
pos_i = np.unique(idx % total)                                # template position (either strand) with a count; sparse, avoids a dense 2*total array
names = [c for c in np.unique(w["contig"]) if c not in set(a.val_contigs)]
rng = np.random.default_rng(a.seed); rng.shuffle(names)
out, sc, used = [], [], 0.0
for name in names:
    if used >= a.max_bp: break
    sel = np.flatnonzero(w["contig"] == name); ln = int((w["end"][sel] - w["start"][sel]).sum())
    pred, _ = predict_subset(a.ckpt, a.asm, "train", contigs=[name])      # NOTE allocates 2*total floats lazily; only this contig's part is touched
    gp = np.asarray(A.gpos("train"))
    for s, e, o in zip(w["start"][sel], w["end"][sel], w["toff"][sel]):
        p = np.maximum(pred[o:o + (e - s)], pred[total + o:total + o + (e - s)])      # best strand score per position
        c = np.zeros(e - s, bool); a0, a1 = np.searchsorted(pos_i, [o, o + (e - s)]); c[pos_i[a0:a1] - o] = True
        # dilate observed positives by +-w
        cs = np.cumsum(np.concatenate([[0], c.astype(np.int32)])); i = np.arange(len(c))
        near = (cs[np.minimum(i + a.w + 1, len(c))] - cs[np.maximum(i - a.w, 0)]) > 0
        p = np.where(near, -np.inf, p)
        k = int(max(1, (e - s) / 1e6 * a.per_mb)); k = min(k, len(p))
        top = np.argpartition(-p, k - 1)[:k]; top = top[np.isfinite(p[top])]
        out.append(gp[o + top]); sc.append(p[top])
    used += ln; del pred
    print(name, "bp", ln, "mined", sum(len(x) for x in out), flush=True)
allg = np.concatenate(out); alls = np.concatenate(sc)
keep = int(used / 1e6 * a.per_mb); o_ = np.argsort(-alls)[:keep]               # GLOBAL top-scoring false positives (per-interval picks alone are weak: ~2 kb intervals)
hn = np.unique(allg[o_]); np.save(a.out, hn); print("saved", a.out, len(hn), "centres from", used / 1e6, "Mb", flush=True)
