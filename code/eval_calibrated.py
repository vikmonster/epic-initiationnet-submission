"""Score a checkpoint with the quantisation exponent tuned on held-out train contigs.

Two-stage, no test leakage in the tuning:
  1. predict the held-out train contigs, sweep alpha, pick the largest alpha whose AUPRC is
     still >= keep_frac of the best AUPRC over the sweep;
  2. predict the test subset and score it at that alpha.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastscore as fs

ALPHAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9]


def rank_scores(lograte, sel):
    x = np.where(sel, lograte.astype(np.float64), -np.inf)
    o = np.argsort(-x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[o] = np.arange(1, len(x) + 1)
    return r


def apply_alpha(ranks, sel, alpha, n_sel):
    p = np.zeros(len(ranks))
    p[sel] = (1.0 - (ranks[sel] - 1) / n_sel) if alpha == 0 else np.exp(-alpha * np.log(ranks[sel]))
    return p


def tune_alpha(lograte, truth, sel, keep_frac=0.995):
    ranks = rank_scores(lograte, sel)
    n = int(sel.sum())
    out = []
    for a in ALPHAS:
        r = fs.score(apply_alpha(ranks, sel, a, n), truth, sel)
        out.append((a, r["prauc"], r["spearman"]))
    best = max(v[1] for v in out)
    ok = [v[0] for v in out if v[1] >= keep_frac * best]
    return max(ok), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--asm", default="jaNemVect1.1")
    ap.add_argument("--holdout", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--keep-frac", type=float, default=0.995)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import predict as pr
    import epicdata as ed

    lr_h, A = pr.predict_subset(args.ckpt, args.asm, "train", contigs=args.holdout)
    w = A.wl("train")
    keep = np.zeros(w["total"], bool)
    for name in args.holdout:
        s = w["contig"] == name
        for a0, b0, o in zip(w["start"][s], w["end"][s], w["toff"][s]):
            keep[o:o + (b0 - a0)] = True
    sel = np.concatenate([keep, keep])
    y = A.targets("train")
    alpha, grid = tune_alpha(lr_h, y, sel, args.keep_frac)
    del lr_h, y

    lr_t, A = pr.predict_subset(args.ckpt, args.asm, "test")
    nm = pr.n_mask(A, "test")
    gt = np.loadtxt(f"epic/unpacked/{args.asm}/ground_truth/csRNA-test.txt.gz", dtype=np.int32)
    h1 = np.loadtxt(f"epic/unpacked/{args.asm}/scoring/mask1-test.txt.gz", dtype=bool)
    full = ~nm
    ranks = rank_scores(np.where(nm, -np.inf, lr_t), full)
    p = apply_alpha(ranks, full, alpha, int(full.sum()))
    rec = dict(name=args.name, alpha=alpha, levels=int(len(np.unique(fs.quantise(p)))),
               holdout_grid=[[a, round(pa, 5), round(sp, 4)] for a, pa, sp in grid])
    for tag, m in (("h1", h1), ("h2", ~h1)):
        r = fs.score(p, gt, m)
        rec[f"prauc_{tag}"] = round(r["prauc"], 5)
        rec[f"spear_{tag}"] = round(r["spearman"], 4)
    rec["prauc_mean"] = round(0.5 * (rec["prauc_h1"] + rec["prauc_h2"]), 5)
    rec["spear_mean"] = round(0.5 * (rec["spear_h1"] + rec["spear_h2"]), 4)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "holdout_grid"}), flush=True)


if __name__ == "__main__":
    main()
