"""Extract strand-oriented sequence windows around the most-supported initiation sites of TRAIN contigs (for motif discovery).
usage: extract_windows.py --asm A --n 20000 --half 500 --out F.npz [--exclude contigs...]
Output: codes (N, 2*half+1) uint8 (0-3 upper ACGT, 4-7 lower, 8 N), counts, strand; window is oriented so the initiation base is the centre on the + strand."""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
ap = argparse.ArgumentParser(); ap.add_argument("--asm", required=True); ap.add_argument("--n", type=int, default=20000); ap.add_argument("--half", type=int, default=500)
ap.add_argument("--out", required=True); ap.add_argument("--min-count", type=int, default=2); ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--top", action="store_true", help="take the highest-count sites instead of a random sample (top sites are dominated by artefacts)")
a = ap.parse_args()
A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]
sp = pd.read_csv(f"{ed.SPARSE}/{a.asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"])
sp = sp[sp.n >= a.min_count]
sp = sp.sort_values("n", ascending=False).head(int(a.n * 1.5)) if a.top else sp.sample(n=min(len(sp), int(a.n * 1.5)), random_state=0)
idx = sp.idx.values.astype(np.int64); n = sp.n.values; minus = idx >= total; i = idx % total
g = np.asarray(A.gpos("train")[i], dtype=np.int64)
lo, hi = A.contig_bounds("train") if False else (None, None)
# contig bounds per hit via the contig table
names = np.array(list(A.meta["contigs"].keys())); offs = np.array([A.meta["contigs"][c]["off"] for c in names]); lens = np.array([A.meta["contigs"][c]["len"] for c in names])
o = np.argsort(offs); names, offs, lens = names[o], offs[o], lens[o]
j = np.searchsorted(offs, g, side="right") - 1
ok = (g - a.half >= offs[j]) & (g + a.half < offs[j] + lens[j]) & ~np.isin(names[j], a.exclude)
codes = np.empty((ok.sum(), 2 * a.half + 1), np.uint8); cnt = n[ok]; st = minus[ok]; gg = g[ok]
for k, (p, m) in enumerate(zip(gg, st)):
    s = np.asarray(A.seq[p - a.half:p + a.half + 1])
    if m:                                                         # reverse complement: base b (0-3 upper / 4-7 lower) -> 3-b within its case
        s = s[::-1].copy(); u = s < 8; s[u] = np.where(s[u] >= 4, 4 + (3 - (s[u] - 4)), 3 - s[u])
    codes[k] = s
good = (codes == 8).sum(1) == 0
codes, cnt, st = codes[good][:a.n], cnt[good][:a.n], st[good][:a.n]
np.savez_compressed(a.out, codes=codes, counts=cnt, strand=st); print("saved", a.out, codes.shape, "count range", cnt.min(), cnt.max(), flush=True)
