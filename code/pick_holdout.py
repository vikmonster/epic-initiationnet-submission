"""Choose held-out train contigs for one assembly.

Two disjoint groups are needed: one to tune the quantisation exponent, one to report metrics
from. Contigs are picked so that each group's positive rate is as close as possible to the
assembly-wide rate, because the rate drives both metrics directly. Contigs are taken in
alternating order into the two groups, smallest deviation first, until each group reaches
`--target-frac` of the training bp.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed


def greedy_group(names, bp, pos, avail, target_bp, global_rate):
    """Accumulate contigs, each step taking the one that brings the group's cumulative
    positive rate closest to the assembly-wide rate, until the bp target is met."""
    sel, s_bp, s_pos = [], 0, 0
    while s_bp < target_bp and avail:
        best, best_dev = None, None
        for k in avail:
            r = (s_pos + pos[k]) / (2 * (s_bp + bp[k]))
            dev = abs(r - global_rate)
            # prefer contigs that also get us closer to the size target
            if best_dev is None or dev < best_dev:
                best, best_dev = k, dev
        sel.append(best); s_bp += int(bp[best]); s_pos += int(pos[best])
        avail.remove(best)
    return sel, s_bp, s_pos


def pick(asm, target_frac=0.08, min_bp=None):
    A = ed.Assembly(asm)
    w = A.wl("train")
    y = A.targets("train")
    tot = w["total"]
    nz = np.flatnonzero(y)
    j = np.searchsorted(w["toff"], nz % tot, side="right") - 1
    counts = {}
    for name, c in zip(*np.unique(w["contig"][j], return_counts=True)):
        counts[name] = int(c)
    all_names, all_bp = [], []
    for name in np.unique(w["contig"]):
        s = w["contig"] == name
        all_names.append(name)
        all_bp.append(int((w["end"][s] - w["start"][s]).sum()))
    total_bp = int(np.sum(all_bp))
    if min_bp is None:
        # keep contigs big enough that a handful reaches the target, but allow fragmented
        # assemblies (thousands of small contigs) to contribute at all
        min_bp = max(100_000, total_bp // 1000)
    names, bp, pos = [], [], []
    for name, b in zip(all_names, all_bp):
        if b >= min_bp:
            names.append(name); bp.append(b); pos.append(counts.get(name, 0))
    bp = np.array(bp, dtype=np.int64); pos = np.array(pos, dtype=np.int64)
    global_rate = float(y.astype(bool).sum() / (2 * tot))
    target = target_frac * total_bp
    avail = set(range(len(names)))
    out = dict(assembly=asm, global_rate=round(global_rate, 6), train_bp=total_bp,
               min_contig_bp=int(min_bp), n_contigs_considered=len(names))
    for g in ("tune", "report"):
        sel, s_bp, s_pos = greedy_group(names, bp, pos, avail, target, global_rate)
        out[g] = [names[k] for k in sel]
        out[f"{g}_bp"] = s_bp
        out[f"{g}_pos"] = s_pos
        out[f"{g}_rate"] = round(s_pos / (2 * s_bp), 6) if s_bp else None
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("assemblies", nargs="+")
    ap.add_argument("--target-frac", type=float, default=0.05)
    ap.add_argument("--out", default="epic/runs/holdouts.json")
    args = ap.parse_args()
    all_out = {}
    if os.path.exists(args.out):
        all_out = json.load(open(args.out))
    for asm in args.assemblies:
        if asm in all_out:
            print("kept", asm, flush=True)
            continue
        all_out[asm] = pick(asm, args.target_frac)
        print(json.dumps(all_out[asm]), flush=True)
    json.dump(all_out, open(args.out, "w"), indent=1)
