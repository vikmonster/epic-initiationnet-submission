"""Data access for the EPIC challenge.

Sequence codes on disk (from prep_genome.py): 0-3 = upper ACGT, 4-7 = lower acgt, 8 = N/other.
Template index space: [plus block of length total_bp][minus block of length total_bp],
whitelist intervals in file order, positions ascending within an interval (both strands).
"""
import json, os
import numpy as np

PREP = os.environ.get("EPIC_PREP", "epic/prep")
SPARSE = os.environ.get("EPIC_SPARSE", "epic/sparse")

# code -> letter id (A,C,G,T,N) = 0..4 ; and complement in letter-id space
LETTER = np.array([0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=np.int8)
COMP = np.array([3, 2, 1, 0, 4], dtype=np.int8)
IS_LOWER = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)


class Assembly:
    def __init__(self, asm):
        self.asm = asm
        self.meta = json.load(open(f"{PREP}/{asm}/contigs.json"))
        self.seq = np.memmap(f"{PREP}/{asm}/seq.u8", dtype=np.uint8, mode="r")
        self._wl = {}
        self._gpos = {}

    def wl(self, sub):
        if sub not in self._wl:
            z = np.load(f"{PREP}/{asm_path(self.asm)}/wl_{sub}.npz", allow_pickle=True)
            self._wl[sub] = dict(contig=z["contig"], start=z["start"].astype(np.int64),
                                 end=z["end"].astype(np.int64), toff=z["toff"].astype(np.int64),
                                 total=int(z["total_bp"]))
        return self._wl[sub]

    def gpos(self, sub):
        """Global seq offset for every plus-block template position (length total_bp)."""
        if sub in self._gpos:
            return self._gpos[sub]
        cache = f"{PREP}/{self.asm}/gpos_{sub}.npy"
        if os.path.exists(cache):
            g = np.load(cache, mmap_mode="r")
        else:
            w = self.wl(sub)
            g = np.empty(w["total"], dtype=np.int64)
            for name, s, e, o in zip(w["contig"], w["start"], w["end"], w["toff"]):
                base = self.meta["contigs"][name]["off"]
                g[o:o + (e - s)] = np.arange(base + s, base + e, dtype=np.int64)
            np.save(cache, g)
            g = np.load(cache, mmap_mode="r")
        self._gpos[sub] = g
        return g

    def total(self, sub):
        return self.wl(sub)["total"]

    def contig_bounds(self, sub):
        """(lo, hi) global seq offsets of the contig containing each plus-block position."""
        w = self.wl(sub)
        lo = np.empty(w["total"], dtype=np.int64)
        hi = np.empty(w["total"], dtype=np.int64)
        for name, s, e, o in zip(w["contig"], w["start"], w["end"], w["toff"]):
            c = self.meta["contigs"][name]
            lo[o:o + (e - s)] = c["off"]
            hi[o:o + (e - s)] = c["off"] + c["len"]
        return lo, hi

    def targets(self, sub="train"):
        """Dense count array over the full template (plus block then minus block)."""
        t = np.zeros(2 * self.total(sub), dtype=np.int32)
        if sub == "train":
            import pandas as pd
            sp = pd.read_csv(f"{SPARSE}/{self.asm}.cs_train.tsv.gz", sep="\t", header=None,
                             names=["idx", "n"], dtype={"idx": np.int64, "n": np.int32})
            t[sp.idx.values] = sp.n.values
        else:
            raise ValueError("test targets are only available for the toy assembly")
        return t


def asm_path(asm):
    return asm


def context(asmobj, sub, tidx, offsets, gpos=None, lo=None, hi=None):
    """Letter ids (0..4) of the sequence context around template positions `tidx`.

    `offsets` are relative to the initiation base in transcript 5'->3' direction, so
    offset -1 is the base immediately upstream on that strand. Returns (len(tidx), len(offsets)).
    """
    total = asmobj.total(sub)
    if gpos is None:
        gpos = asmobj.gpos(sub)
    minus = tidx >= total
    base = np.asarray(gpos[np.where(minus, tidx - total, tidx)], dtype=np.int64)
    out = np.empty((len(tidx), len(offsets)), dtype=np.int8)
    for k, o in enumerate(offsets):
        g = np.where(minus, base - o, base + o)
        if lo is not None:
            g = np.clip(g, lo_of(lo, tidx, total), hi_of(hi, tidx, total) - 1)
        else:
            g = np.clip(g, 0, len(asmobj.seq) - 1)
        v = LETTER[asmobj.seq[g]]
        out[:, k] = np.where(minus, COMP[v], v)
    return out


def lo_of(lo, tidx, total):
    return lo[np.where(tidx >= total, tidx - total, tidx)]


def hi_of(hi, tidx, total):
    return hi[np.where(tidx >= total, tidx - total, tidx)]
