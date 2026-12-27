"""Train the base-resolution initiation model on one assembly.

Windows are drawn from whitelist territory in genomic coordinates; targets are scattered from
the sparse pooled track. Loss is Poisson NLL over whitelist positions of the central crop,
computed jointly for both strands via the RC-equivariant forward pass.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epicdata as ed
import fastscore as fs
from model import InitiationNet, code_table, encode, rc, poisson_loss


class WindowSampler:
    """Genomic-coordinate windows with sparse targets and a whitelist mask."""

    def __init__(self, asm, sub="train", val_contigs=(), rng=0):
        self.A = ed.Assembly(asm)
        self.sub = sub
        w = self.A.wl(sub)
        self.meta = self.A.meta
        self.rng = np.random.default_rng(rng)
        # whitelist intervals in global seq coordinates
        offs = np.array([self.meta["contigs"][c]["off"] for c in w["contig"]], dtype=np.int64)
        self.g_start = offs + w["start"]
        self.g_end = offs + w["end"]
        self.contig = w["contig"]
        self.c_lo = offs
        self.c_hi = offs + np.array([self.meta["contigs"][c]["len"] for c in w["contig"]],
                                    dtype=np.int64)
        order = np.argsort(self.g_start)
        self.g_start, self.g_end = self.g_start[order], self.g_end[order]
        self.contig, self.c_lo, self.c_hi = self.contig[order], self.c_lo[order], self.c_hi[order]
        # sparse targets -> global coordinate + strand
        y = self.A.targets(sub)
        nz = np.flatnonzero(y)
        total = w["total"]
        strand = (nz >= total).astype(np.int8)
        i = nz % total
        gp = np.asarray(self.A.gpos(sub))[i]
        o = np.argsort(gp, kind="stable")
        self.t_g, self.t_strand, self.t_n = gp[o], strand[o], y[nz][o].astype(np.float32)
        # split contigs into train / val
        self.val_mask = np.isin(self.contig, np.array(list(val_contigs), dtype=self.contig.dtype))
        self.pool = {}
        for tag, m in (("train", ~self.val_mask), ("val", self.val_mask)):
            ivl = np.flatnonzero(m)
            lens = (self.g_end[ivl] - self.g_start[ivl]).astype(np.float64)
            self.pool[tag] = dict(ivl=ivl, cum=np.cumsum(lens), tot=lens.sum())
        # positive positions available for enriched sampling, restricted to train contigs
        keep = np.zeros(len(self.t_g), bool)
        tr_ivl = self.pool["train"]["ivl"]
        j = np.searchsorted(self.g_start, self.t_g, side="right") - 1
        ok = (j >= 0) & (self.t_g < self.g_end[np.clip(j, 0, len(self.g_end) - 1)])
        keep[ok] = ~self.val_mask[j[ok]]
        self.pos_train = self.t_g[keep]

    def batch(self, n, L, pos_frac=0.5, device="cuda"):
        half = L // 2
        centres = np.empty(n, dtype=np.int64)
        npos = int(round(n * pos_frac))
        if npos:
            centres[:npos] = self.rng.choice(self.pos_train, npos)
        p = self.pool["train"]
        u = self.rng.random(n - npos) * p["tot"]
        k = np.searchsorted(p["cum"], u)
        ivl = p["ivl"][k]
        base = self.g_start[ivl]
        span = (self.g_end[ivl] - base)
        centres[npos:] = base + (u - np.concatenate([[0.0], p["cum"][:-1]])[k]).astype(np.int64) % span
        return self._make(centres, L, device)

    def val_windows(self, L, stride=None):
        stride = stride or L // 2
        p = self.pool["val"]
        out = []
        for k in p["ivl"]:
            for s in range(self.g_start[k], self.g_end[k], stride):
                out.append(s + L // 2)
        return np.array(out, dtype=np.int64)

    def _make(self, centres, L, device):
        half = L // 2
        lo = centres - half
        j = np.searchsorted(self.g_start, centres, side="right") - 1
        j = np.clip(j, 0, len(self.g_start) - 1)
        lo = np.clip(lo, self.c_lo[j], self.c_hi[j] - L)
        seq = np.empty((len(centres), L), dtype=np.uint8)
        mask = np.zeros((len(centres), L), dtype=np.float32)
        tgt = np.zeros((len(centres), 2, L), dtype=np.float32)
        S = self.A.seq
        for b, a in enumerate(lo):
            seq[b] = S[a:a + L]
            # whitelist mask: intervals overlapping [a, a+L)
            k0 = np.searchsorted(self.g_end, a, side="right")
            k1 = np.searchsorted(self.g_start, a + L, side="left")
            for k in range(k0, k1):
                s = max(self.g_start[k], a) - a
                e = min(self.g_end[k], a + L) - a
                if e > s:
                    mask[b, s:e] = 1.0
            i0 = np.searchsorted(self.t_g, a, side="left")
            i1 = np.searchsorted(self.t_g, a + L, side="left")
            if i1 > i0:
                tgt[b, self.t_strand[i0:i1], self.t_g[i0:i1] - a] = self.t_n[i0:i1]
        return (torch.from_numpy(seq).to(device), torch.from_numpy(tgt).to(device),
                torch.from_numpy(mask).to(device))


def forward_both(net, codes, table):
    x = encode(codes, table)
    plus = net(x)
    minus = net(rc(x)).flip(-1)
    return plus, minus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", default="jaNemVect1.1")
    ap.add_argument("--val-contigs", nargs="*", default=[])
    ap.add_argument("--length", type=int, default=8192)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-frac", type=float, default=0.5)
    ap.add_argument("--tower", nargs="*", type=int, default=[96, 128, 160, 192])
    ap.add_argument("--ch-local", type=int, default=64)
    ap.add_argument("--out", default="epic/runs/dev")
    ap.add_argument("--log-every", type=int, default=250)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    smp = WindowSampler(args.asm, "train", val_contigs=args.val_contigs)
    net = InitiationNet(ch_local=args.ch_local, tower=tuple(args.tower)).to(dev)
    table = code_table(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.05)
    # bfloat16, not float16: activations in the wider towers exceed the fp16 range and produce
    # NaN log-rates that no clamp can recover. bf16 has the fp32 exponent range, so no
    # GradScaler is needed and there are no skipped steps.
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    c = args.crop
    hist = []
    skipped = nonfinite = 0
    run_loss = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        codes, tgt, mask = smp.batch(args.batch, args.length, args.pos_frac, dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            plus, minus = forward_both(net, codes, table)
            m = mask[:, c:-c]
            loss = 0.5 * (poisson_loss(plus[:, c:-c], tgt[:, 0, c:-c], m) +
                          poisson_loss(minus[:, c:-c], tgt[:, 1, c:-c], m))
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
        else:
            nonfinite += 1
            skipped += 1
            gn = torch.tensor(0.0)
        run_loss = float(loss) if run_loss is None else 0.99 * run_loss + 0.01 * float(loss)
        sched.step()
        if step % args.log_every == 0 or step == 1:
            hist.append(dict(step=step, loss=round(run_loss, 5), batch_loss=round(float(loss), 5),
                             grad_norm=round(float(gn), 3), skipped=skipped, nonfinite=nonfinite,
                             sec=round(time.time() - t0, 1)))
            print(json.dumps(hist[-1]), flush=True)
    torch.save(dict(model=net.state_dict(), args=vars(args)), f"{args.out}/ckpt.pt")
    json.dump(hist, open(f"{args.out}/hist.json", "w"))
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
