"""Chunked memory-lean evaluator (successor of eval_lean.py). Same semantics and results, lower peak RAM:
no int64 index / gpos arrays for whole groups (built per whitelist interval), no float64 temporaries over
whole groups (levels are computed per rank-chunk and scattered), labels and levels kept as int32/bool."""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastscore as fs, epicdata as ed
from eval_calibrated import ALPHAS
import predict as pr


def sparse_sorted(asm):
    sp = pd.read_csv(f"{ed.SPARSE}/{asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"],
                     dtype={"idx": np.int64, "n": np.int32})
    idx, n = sp.idx.values, sp.n.values
    if not (np.diff(idx) > 0).all():
        o = np.argsort(idx, kind="stable"); idx, n = idx[o], n[o]
    return idx, n


def prep_group(lr_full, A, names, sp_idx, sp_n):
    """Non-N held-out positions of the named contigs in template order (plus block then minus block)."""
    w = A.wl("train"); total = w["total"]; gpos = A.gpos("train")
    parts = []
    for name in names:
        s = w["contig"] == name
        parts += [(int(o), int(b - a)) for a, b, o in zip(w["start"][s], w["end"][s], w["toff"][s])]
    parts.sort()
    notN = [np.asarray(A.seq[np.asarray(gpos[o:o + n])]) != 8 for o, n in parts]
    lrs, ys = [], []
    for strand in (0, 1):
        for (o, n), keep in zip(parts, notN):
            base = strand * total + o
            lo, hi = np.searchsorted(sp_idx, [base, base + n])
            y = np.zeros(n, np.int32)
            if hi > lo: y[sp_idx[lo:hi] - base] = sp_n[lo:hi]
            lrs.append(np.asarray(lr_full[base:base + n])[keep]); ys.append(y[keep])
    lr = np.concatenate(lrs); y = np.concatenate(ys); del lrs, ys
    return lr, y


def levels_for(order, n, alpha, chunk=1 << 24):
    lev = np.empty(n, np.int32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk); r = np.arange(s + 1, e + 1, dtype=np.float64)
        v = (1.0 - (r - 1) / n) if alpha == 0 else np.exp(-alpha * np.log(r))
        lev[order[s:e]] = np.rint(np.clip(v, 0.0, 1.0) * fs.SCALE).astype(np.int32)
    return lev


def score_levels(lev, y):
    lab = y > 0
    return fs.prauc_from_levels(lev, lab), fs.spearman_dense(lev[lab], y[lab])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--asm", required=True)
    ap.add_argument("--tune", nargs="+", required=True); ap.add_argument("--report", nargs="+", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--keep-frac", type=float, default=0.995)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lr_full, A = pr.predict_subset(args.ckpt, args.asm, "train", contigs=sorted(set(args.tune) | set(args.report)))
    sp_idx, sp_n = sparse_sorted(args.asm)
    lr, y = prep_group(lr_full, A, args.tune, sp_idx, sp_n)
    n_t = len(lr); order = np.argsort(-lr, kind="stable"); del lr
    grid = []
    for a in ALPHAS:
        p, s = score_levels(levels_for(order, n_t, a), y); grid.append((a, p, s))
    del order, y
    best = max(v[1] for v in grid); alpha = max(a for a, pa, _ in grid if pa >= args.keep_frac * best)
    lr, y = prep_group(lr_full, A, args.report, sp_idx, sp_n); del lr_full
    n_r = len(lr); order = np.argsort(-lr, kind="stable"); del lr
    lev = levels_for(order, n_r, alpha); del order
    pr_, sp_ = score_levels(lev, y)
    rec = dict(name=args.name, asm=args.asm, alpha=alpha, levels=int(len(np.unique(lev))),
               tune_contigs=args.tune, report_contigs=args.report, n_report=int(n_r), n_positive=int((y > 0).sum()),
               prauc=round(pr_, 5), spearman=round(sp_, 4),
               tune_grid=[[a, round(pa, 5), round(sp, 4)] for a, pa, sp in grid], lean=2)
    with open(args.out, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "tune_grid"}), flush=True)


if __name__ == "__main__":
    main()
