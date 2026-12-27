"""Encode EPIC genomes to flat uint8 arrays and build template-index metadata.

Per assembly writes into epic/prep/<ASM>/:
  seq.u8         concatenated per-contig codes (A,C,G,T=0..3 upper, 4..7 lower, 8=other/N)
  contigs.json   {name: {off, len, subsets:[...]}} plus assembly-level info
  wl_<sub>.npz   whitelist intervals + template offsets for sub in {train,test}
Only contigs present in whitelist.train/test are kept.
"""
import gzip, json, os, sys
import numpy as np

LUT = np.full(256, 8, dtype=np.uint8)
for i, b in enumerate("ACGT"):
    LUT[ord(b)] = i
    LUT[ord(b.lower())] = i + 4


def read_bed3(path):
    c, s, e = [], [], []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.split("\t")
            c.append(f[0]); s.append(int(f[1])); e.append(int(f[2]))
    return np.array(c), np.array(s, dtype=np.int64), np.array(e, dtype=np.int64)


def prep(root, asm, outdir):
    fp = f"{root}/{asm}/for_participants"
    os.makedirs(outdir, exist_ok=True)
    wl = {}
    for sub in ("train", "test"):
        c, s, e = read_bed3(f"{fp}/whitelist.{sub}.bed.gz")
        ln = e - s
        off = np.concatenate([[0], np.cumsum(ln)[:-1]])   # plus-strand template offset
        total = int(ln.sum())
        wl[sub] = dict(c=c, s=s, e=e, off=off, total=total)
        np.savez(f"{outdir}/wl_{sub}.npz", contig=c, start=s, end=e, toff=off,
                 total_bp=np.int64(total))
    need = {}
    for sub in ("train", "test"):
        for name in wl[sub]["c"]:
            need.setdefault(name, set()).add(sub)

    index, cur = {}, 0
    with gzip.open(f"{root}/{asm}/genome/genome.fa.gz", "rb") as fh, \
         open(f"{outdir}/seq.u8", "wb") as out:
        state = dict(name=None, keep=False, chunks=[], cur=0)

        def flush():
            if state["keep"] and state["chunks"]:
                arr = LUT[np.frombuffer(b"".join(state["chunks"]), dtype=np.uint8)]
                out.write(arr.tobytes())
                index[state["name"]] = dict(off=state["cur"], len=int(arr.size),
                                            subsets=sorted(need[state["name"]]))
                state["cur"] += int(arr.size)
            state["chunks"] = []

        for line in fh:
            if line[:1] == b">":
                flush()
                state["name"] = line[1:].split()[0].decode()
                state["keep"] = state["name"] in need
            elif state["keep"]:
                state["chunks"].append(line.strip())
        flush()
        cur = state["cur"]

    missing = sorted(set(need) - set(index))
    meta = dict(assembly=asm, total_bp=cur, contigs=index, missing=missing,
                wl_total={k: wl[k]["total"] for k in wl})
    json.dump(meta, open(f"{outdir}/contigs.json", "w"))
    return meta


if __name__ == "__main__":
    root, outroot = "epic/unpacked", "epic/prep"
    for asm in sys.argv[1:]:
        m = prep(root, asm, f"{outroot}/{asm}")
        print(asm, "contigs", len(m["contigs"]), "bp", m["total_bp"],
              "missing", len(m["missing"]), "wl", m["wl_total"], flush=True)
