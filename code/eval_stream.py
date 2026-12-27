"""Streaming held-out evaluator: constant memory (one contig of predictions at a time), runs on CUDA, Apple MPS or CPU.

Same scoring semantics as eval_lean2 / eval_ens (non-N whitelisted positions of the named contigs, both strands, rank^-alpha levels at 5-decimal
resolution, tune contigs pick alpha, report contigs are scored), but the global sort is replaced by a histogram of order-preserving 24-bit score keys
(16.8M bins). Ranks, levels, AUPRC and Spearman are computed from the histogram plus the (few) positives, so peak RAM is ~ one contig of predictions
(2 x length x 4 B x 2) + ~1 GB. Positions that share a bin get the level of the bin's mid-rank (tiny approximation; validated against eval_lean2).
usage: eval_stream.py --ckpts a.pt [b.pt ...] --asm A --tune C.. --report C.. --name N --out species_eval.jsonl [--rule joint|keep] [--device auto]
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed, fastscore as fs
from model import build_net, code_table, encode, rc
from eval_lean2 import sparse_sorted
from eval_calibrated import ALPHAS

NB_BITS = 24; NB = 1 << NB_BITS; SH = 32 - NB_BITS; S = fs.SCALE


def pick_device(d):
    if d != "auto": return d
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_nets(ckpts, dev):
    nets = []
    for c in ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        net = build_net(ck["args"]); net.load_state_dict(ck["model"]); nets.append(net.to(dev).eval())
    return nets


@torch.no_grad()
def predict_contig(nets, A, name, dev, length=8192, crop=512, batch=16):
    """Ensemble-mean log-rate for one contig: float32 (2, len) [plus, minus]."""
    c = A.meta["contigs"][name]; off, ln = c["off"], c["len"]; table = code_table(dev)
    acc = np.zeros((2, ln), np.float32); step = length - 2 * crop
    starts = list(range(-crop, ln - crop, step))
    use_amp = dev == "cuda"
    for b0 in range(0, len(starts), batch):
        chunk = starts[b0:b0 + batch]; buf = np.zeros((len(chunk), length), np.uint8)
        for i, s in enumerate(chunk):
            lo, hi = max(s, 0), min(s + length, ln)
            buf[i, lo - s:hi - s] = A.seq[off + lo:off + hi]
            if lo > s: buf[i, :lo - s] = 8
            if hi < s + length: buf[i, hi - s:] = 8
        codes = torch.from_numpy(buf).to(dev); lp = lm = None
        for net in nets:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                x = encode(codes, table); p = net(x).float(); m = net(rc(x)).flip(-1).float()
            lp = p if lp is None else lp + p; lm = m if lm is None else lm + m
        lp = (lp / len(nets))[:, crop:length - crop].cpu().numpy(); lm = (lm / len(nets))[:, crop:length - crop].cpu().numpy()
        for i, s in enumerate(chunk):
            a0 = s + crop; e0 = min(a0 + step, ln)
            if e0 <= a0: continue
            acc[0, a0:e0] = lp[i, :e0 - a0]; acc[1, a0:e0] = lm[i, :e0 - a0]
    return acc


def keys(lr):
    u = np.ascontiguousarray(lr, dtype=np.float32).view(np.uint32)
    k = np.where(u >> 31 == 1, ~u, u | np.uint32(0x80000000))
    return (k >> SH).astype(np.int64)


def levels_per_bin(tot, alpha):
    """tot: counts per bin (ascending score). Returns int32 level per bin (same indexing)."""
    rev = tot[::-1].astype(np.float64); n = rev.sum()
    before = np.cumsum(rev) - rev; r = before + (rev + 1.0) / 2.0          # mid rank (1-based)
    v = (1.0 - (r - 1.0) / n) if alpha == 0 else np.exp(-alpha * np.log(np.maximum(r, 1.0)))
    return np.rint(np.clip(v, 0.0, 1.0) * S).astype(np.int32)[::-1]


def ap_from_hist(pos, tot):
    P = int(pos.sum())
    if P == 0: return 0.0
    tp = np.cumsum(pos[::-1]); n = np.cumsum(tot[::-1]); keep = np.diff(np.concatenate([[0], n])) > 0
    tp, n = tp[keep], n[keep]; recall = tp / P; precision = tp / n
    dr = np.diff(np.concatenate([[0.0], recall])); return float(np.clip((dr * precision).sum(), 0.0, 1.0))


def score_group(tot, pbin, pcnt, alpha):
    lev_bin = levels_per_bin(tot, alpha); lp = lev_bin[pbin]
    tot_lev = np.bincount(lev_bin, weights=tot.astype(np.float64), minlength=S + 1).astype(np.int64)
    pos_lev = np.bincount(lp, minlength=S + 1).astype(np.int64)
    return ap_from_hist(pos_lev, tot_lev), fs.spearman_dense(lp, pcnt), int(len(np.unique(lev_bin[tot > 0])))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--asm", required=True)
    ap.add_argument("--tune", nargs="+", required=True); ap.add_argument("--report", nargs="+", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True); ap.add_argument("--rule", default="joint"); ap.add_argument("--max-alpha", type=float, default=0.7, help="cap on the alpha chosen by the joint rule (board result: alpha .8 overshoots)")
    ap.add_argument("--keep-frac", type=float, default=0.995); ap.add_argument("--device", default="auto"); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--length", type=int, default=8192); ap.add_argument("--crop", type=int, default=512)
    a = ap.parse_args(); dev = pick_device(a.device); nets = load_nets(a.ckpts, dev)
    A = ed.Assembly(a.asm); w = A.wl("train"); total = w["total"]; sp_idx, sp_n = sparse_sorted(a.asm)
    H = {"tune": np.zeros(NB, np.int64), "report": np.zeros(NB, np.int64)}; PB = {"tune": [], "report": []}; PC = {"tune": [], "report": []}
    t0 = time.time()
    for grp, names in (("tune", a.tune), ("report", a.report)):
        for name in names:
            pred = predict_contig(nets, A, name, dev, length=a.length, crop=a.crop, batch=a.batch); c = A.meta["contigs"][name]; off = c["off"]
            sel = np.nonzero(w["contig"] == name)[0]
            for strand in (0, 1):
                bins_parts = []
                for j in sel:
                    s, e, o = int(w["start"][j]), int(w["end"][j]), int(w["toff"][j]); n = e - s
                    keep = np.asarray(A.seq[off + s:off + e]) != 8
                    b = keys(pred[strand, s:e]); bins_parts.append(b[keep])
                    base = strand * total + o; lo, hi = np.searchsorted(sp_idx, [base, base + n])
                    if hi > lo:
                        idx = sp_idx[lo:hi] - base; k = keep[idx]
                        PB[grp].append(b[idx[k]]); PC[grp].append(sp_n[lo:hi][k])
                if bins_parts: H[grp] += np.bincount(np.concatenate(bins_parts), minlength=NB)
            del pred; print(f"{grp} {name} done t={time.time() - t0:.0f}s", flush=True)
    pb = {g: np.concatenate(PB[g]) if PB[g] else np.zeros(0, np.int64) for g in PB}; pc = {g: np.concatenate(PC[g]) if PC[g] else np.zeros(0, np.int32) for g in PC}
    grid = [(al,) + score_group(H["tune"], pb["tune"], pc["tune"], al)[:2] for al in ALPHAS]
    best = max(v[1] for v in grid)
    if a.rule == "joint": alpha = max([g for g in grid if g[0] <= a.max_alpha], key=lambda v: np.log(max(v[1], 1e-9)) + np.log(max(v[2], 1e-9)))[0]
    else: alpha = max(al for al, p, _ in grid if p >= a.keep_frac * best)
    p_, s_, nlev = score_group(H["report"], pb["report"], pc["report"], alpha)
    rec = dict(name=a.name, asm=a.asm, alpha=alpha, levels=nlev, tune_contigs=a.tune, report_contigs=a.report, n_report=int(H["report"].sum()),
               n_positive=int(len(pc["report"])), prauc=round(p_, 5), spearman=round(s_, 4), rule=a.rule,
               tune_grid=[[al, round(p, 5), round(s, 4)] for al, p, s in grid], lean="stream", device=dev, seconds=round(time.time() - t0),
               ensemble=[os.path.basename(os.path.dirname(c)) for c in a.ckpts])
    with open(a.out, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("tune_grid", "tune_contigs", "report_contigs")}), flush=True)


if __name__ == "__main__":
    main()
