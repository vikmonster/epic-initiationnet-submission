"""EPIC submission writer v2: fast, memory-lean, optional multi-model averaging.

Reads one or more .npy files of per-position log-rates in template order (plus block then minus block, as written
by predict.py), averages them (mean log-rate), forces N positions to level 0, maps ranks to rank^-alpha, quantises to
the 100,001 levels of the 5-decimal format and writes one value per line, gzip-compressed.
Same ranking semantics as make_submission.py / eval_calibrated (ranks among non-N positions, stable sort).
"""
import argparse, gzip, hashlib, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SCALE = 100_000


def levels_from_lograte(lr, nm, alpha, chunk=1 << 24, tail_frac=0.0):
    lr = lr.astype(np.float32, copy=True)
    lr[nm] = -np.inf
    order = np.argsort(-lr, kind="stable"); del lr
    n_ok = int((~nm).sum()); n = len(order)
    lev = np.zeros(n, np.int32)
    cut = int(n_ok * tail_frac) if tail_frac > 0 else n_ok      # ranks beyond the cut share the level of the cut rank (smaller file, ~0 score change)
    for s in range(0, n_ok, chunk):
        e = min(n_ok, s + chunk); r = np.minimum(np.arange(s + 1, e + 1, dtype=np.float64), max(cut, 1))
        v = (1.0 - (r - 1) / n_ok) if alpha == 0 else np.exp(-alpha * np.log(r))
        lev[order[s:e]] = np.rint(np.clip(v, 0.0, 1.0) * SCALE).astype(np.int32)
    return lev


def format_levels(lev):
    """int levels 0..100000 -> bytes of '0.ddddd\\n' (or '1.00000\\n') lines, vectorised."""
    n = len(lev); buf = np.empty((n, 8), np.uint8)
    buf[:, 0] = 48 + (lev >= SCALE); buf[:, 1] = 46
    r = lev % SCALE
    for j in range(5):
        buf[:, 2 + j] = 48 + (r // 10 ** (4 - j)) % 10
    buf[:, 7] = 10
    return buf.tobytes()


def write_gz(lev, path, chunk=1 << 23):
    md5 = hashlib.md5()
    with gzip.open(path, "wb", compresslevel=6) as fh:
        for a in range(0, len(lev), chunk):
            fh.write(format_levels(lev[a:a + chunk]))
    return len(lev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help=".npy log-rate arrays in template order (averaged)")
    ap.add_argument("--asm", required=True); ap.add_argument("--sub", default="test")
    ap.add_argument("--clip", type=float, default=None, help="clip each member's log-rate at this value before averaging (out-of-distribution regions can give log-rates of 100-2000, which then dominate the top ranks of the mean)")
    ap.add_argument("--ood-thresh", type=float, default=None, help="a member log-rate above this (real positives never exceed ~11 on held-out contigs) marks a broken out-of-distribution stretch: that member is ignored there (+-ood-dilate positions) and the other members fill in")
    ap.add_argument("--ood-dilate", type=int, default=1000)
    ap.add_argument("--alpha", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", required=True, help="path to genome_metrics.json")
    ap.add_argument("--tail-frac", type=float, default=0.0, help="flatten the level map beyond this fraction of ranks (e.g. 0.1)")
    ap.add_argument("--summary", default=None, help="optional json file to append the run summary to")
    args = ap.parse_args()
    import epicdata as ed, predict as pr
    cl = (lambda x: np.minimum(x, np.float32(args.clip))) if args.clip is not None else (lambda x: x)
    if args.ood_thresh is None:
        lr = cl(np.load(args.pred[0]).astype(np.float32))
        for p in args.pred[1:]:
            lr += cl(np.load(p).astype(np.float32))
        lr /= len(args.pred)
    else:
        lr = None; cnt = None; stats = []
        for p in args.pred:
            x = cl(np.load(p).astype(np.float32)); bad = x > args.ood_thresh
            nb = int(bad.sum())
            if nb:                                              # dilate the bad mask by +-ood_dilate
                cs = np.cumsum(bad, dtype=np.int32); d = args.ood_dilate; n = len(bad)
                hi = cs[np.minimum(np.arange(n) + d, n - 1)]; lo = np.concatenate([np.zeros(d + 1, np.int32), cs[:n - d - 1]])[:n]
                bad = (hi - lo) > 0; del cs, hi, lo
            stats.append((os.path.basename(p), nb, int(bad.sum())))
            x[bad] = 0.0
            if lr is None: lr = x; cnt = (~bad).astype(np.int8)
            else: lr += x; cnt += (~bad).astype(np.int8)
            del bad
        lr = np.where(cnt > 0, lr / np.maximum(cnt, 1), np.float32(-15.0)).astype(np.float32); del cnt
        for st in stats: print("ood", st, flush=True)
    A = ed.Assembly(args.asm); nm = pr.n_mask(A, args.sub)
    want = json.load(open(args.metrics))["assemblies"][args.asm]["template"][args.sub]["length"]
    assert len(lr) == want == len(nm), (len(lr), want, len(nm))
    lev = levels_from_lograte(lr, nm, args.alpha, tail_frac=args.tail_frac); del lr
    n = write_gz(lev, args.out)
    rec = dict(asm=args.asm, sub=args.sub, alpha=args.alpha, models=[os.path.basename(os.path.dirname(p)) or p for p in args.pred],
               out=args.out, lines=n, expected=want, length_ok=bool(n == want), n_N_forced_zero=int(nm.sum()),
               distinct_levels=int(len(np.unique(lev))), bytes=os.path.getsize(args.out))
    print(json.dumps(rec), flush=True)
    if args.summary:
        with open(args.summary, "a") as fh: fh.write(json.dumps(rec) + "\n")
    sys.exit(0 if n == want else 1)


if __name__ == "__main__":
    main()
