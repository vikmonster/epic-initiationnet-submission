"""train2: train.py plus (a) suspect-position masking, (b) window stitching, (c) seed.

Stitching: a training window is k independent genomic segments separated by `spacer` N bases
(code 8, which the model's N flag recognises). Loss is masked on the spacer and on `edge` bases
at each segment end, so every scored base has real sequence on both sides within its segment.
Inference is unchanged (natural contigs)."""
import argparse, json, os, signal, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import epicdata as ed
from train import WindowSampler, forward_both
from model import build_net, InitiationNet, code_table, poisson_loss, nb_loss, presence_bce, multinomial_loss


def _sparse_counts(asm, kind="cs_train"):
    """Positive training counts as (template index, count), without a dense 2*total array."""
    sp = pd.read_csv(f"{ed.SPARSE}/{asm}.{kind}.tsv.gz", sep="\t", header=None, names=["idx", "n"],
                     dtype={"idx": np.int64, "n": np.int32})
    idx, n = sp.idx.values, sp.n.values
    if not (np.diff(idx) > 0).all():
        o = np.argsort(idx, kind="stable"); idx, n = idx[o], n[o]
    keep = n != 0
    return idx[keep], n[keep]


class SparseWindowSampler(WindowSampler):
    """WindowSampler.__init__ with sparse targets (identical arrays, ~25 GB less RAM on dogfish)."""

    def __init__(self, asm, sub="train", val_contigs=(), rng=0):
        self.A = ed.Assembly(asm)
        self.sub = sub
        w = self.A.wl(sub)
        self.meta = self.A.meta
        self.rng = np.random.default_rng(rng)
        offs = np.array([self.meta["contigs"][c]["off"] for c in w["contig"]], dtype=np.int64)
        self.g_start = offs + w["start"]
        self.g_end = offs + w["end"]
        self.contig = w["contig"]
        self.c_lo = offs
        self.c_hi = offs + np.array([self.meta["contigs"][c]["len"] for c in w["contig"]], dtype=np.int64)
        order = np.argsort(self.g_start)
        self.g_start, self.g_end = self.g_start[order], self.g_end[order]
        self.contig, self.c_lo, self.c_hi = self.contig[order], self.c_lo[order], self.c_hi[order]
        nz, nv = _sparse_counts(asm)
        total = w["total"]
        strand = (nz >= total).astype(np.int8)
        i = nz % total
        gp = np.asarray(self.A.gpos(sub))[i]
        o = np.argsort(gp, kind="stable")
        self.t_g, self.t_strand, self.t_n = gp[o], strand[o], nv[o].astype(np.float32)
        self.val_mask = np.isin(self.contig, np.array(list(val_contigs), dtype=self.contig.dtype))
        self.pool = {}
        for tag, m in (("train", ~self.val_mask), ("val", self.val_mask)):
            ivl = np.flatnonzero(m)
            lens = (self.g_end[ivl] - self.g_start[ivl]).astype(np.float64)
            self.pool[tag] = dict(ivl=ivl, cum=np.cumsum(lens), tot=lens.sum())
        keep = np.zeros(len(self.t_g), bool)
        j = np.searchsorted(self.g_start, self.t_g, side="right") - 1
        ok = (j >= 0) & (self.t_g < self.g_end[np.clip(j, 0, len(self.g_end) - 1)])
        keep[ok] = ~self.val_mask[j[ok]]
        self.pos_train = self.t_g[keep]


class Sampler2(WindowSampler):
    def __init__(self, asm, sub="train", val_contigs=(), rng=0, suspect=None, sparse_targets=False, hardneg=None, hardneg_frac=0.0, rnaseq=False, extra=()):
        self.hn = np.load(hardneg).astype(np.int64) if hardneg else np.empty(0, np.int64); self.hn_frac = hardneg_frac if len(self.hn) else 0.0
        if sparse_targets:
            SparseWindowSampler.__init__(self, asm, sub, val_contigs, rng)
        else:
            super().__init__(asm, sub, val_contigs, rng)
        kinds = list(extra) + (["rn_train"] if rnaseq and "rn_train" not in extra else [])
        self.extra = []                                              # auxiliary sparse targets (provided data, train contigs only): RNA-seq read starts, per-replicate csRNA
        for kind in kinds:
            nz, nv = _sparse_counts(asm, kind); total = self.A.wl(sub)["total"]
            strand = (nz >= total).astype(np.int8); gp = np.asarray(self.A.gpos(sub))[nz % total]; o = np.argsort(gp, kind="stable")
            self.extra.append((gp[o], strand[o], nv[o].astype(np.float32)))
        self.rn = self.extra or None
        self.sus_g = np.empty(0, np.int64)
        if suspect:
            tidx = np.load(suspect); total = self.A.wl(sub)["total"]
            gp = np.asarray(self.A.gpos(sub))[tidx % total]
            self.sus_g = np.sort(gp)
            self.pos_train = np.setdiff1d(self.pos_train, self.sus_g)   # never centre a window on a suspect

    def _centres(self, n, pos_frac):
        centres = np.empty(n, dtype=np.int64); npos = int(round(n * pos_frac))
        if npos: centres[:npos] = self.rng.choice(self.pos_train, npos)
        p = self.pool["train"]; u = self.rng.random(n - npos) * p["tot"]
        k = np.searchsorted(p["cum"], u); ivl = p["ivl"][k]; base = self.g_start[ivl]
        span = self.g_end[ivl] - base
        centres[npos:] = base + (u - np.concatenate([[0.0], p["cum"][:-1]])[k]).astype(np.int64) % span
        nh = int(round((n - npos) * self.hn_frac))          # hard negatives replace part of the uniform background
        if nh: centres[npos:npos + nh] = self.rng.choice(self.hn, nh) + self.rng.integers(-256, 257, nh)
        return centres

    def _make2(self, centres, L):
        seq, tgt, mask = (t.numpy() for t in super()._make(centres, L, "cpu"))
        if self.extra:
            half = L // 2
            j = np.clip(np.searchsorted(self.g_start, centres, side="right") - 1, 0, len(self.g_start) - 1)
            lo = np.clip(centres - half, self.c_lo[j], self.c_hi[j] - L)
            t4 = np.zeros((len(centres), 2 + 2 * len(self.extra), L), np.float32); t4[:, :2] = tgt
            for q, (r_g, r_s, r_n) in enumerate(self.extra):
                for b_, a_ in enumerate(lo):
                    i0, i1 = np.searchsorted(r_g, [a_, a_ + L])
                    if i1 > i0: t4[b_, 2 + 2 * q + r_s[i0:i1], r_g[i0:i1] - a_] = r_n[i0:i1]
            tgt = t4
        if len(self.sus_g):
            half = L // 2
            j = np.clip(np.searchsorted(self.g_start, centres, side="right") - 1, 0, len(self.g_start) - 1)
            lo = np.clip(centres - half, self.c_lo[j], self.c_hi[j] - L)
            for b, a in enumerate(lo):
                i0, i1 = np.searchsorted(self.sus_g, [a, a + L])
                if i1 > i0: mask[b, self.sus_g[i0:i1] - a] = 0.0
        return seq, tgt, mask

    def batch2(self, n, L, pos_frac, device, stitch=1, spacer=512, edge=256):
        if stitch <= 1:
            s, t, m = self._make2(self._centres(n, pos_frac), L)
        else:
            k = stitch; seg = (L - (k - 1) * spacer) // k
            ss, tt, mm = self._make2(self._centres(n * k, pos_frac), seg)
            ss, tt, mm = ss.reshape(n, k, seg), tt.reshape(n, k, 2, seg), mm.reshape(n, k, seg)
            s = np.full((n, L), 8, np.uint8); t = np.zeros((n, 2, L), np.float32); m = np.zeros((n, L), np.float32)
            for i in range(k):
                o = i * (seg + spacer)
                s[:, o:o + seg] = ss[:, i]; t[:, :, o:o + seg] = tt[:, i]; m[:, o:o + seg] = mm[:, i]
                m[:, o:o + edge] = 0; m[:, o + seg - edge:o + seg] = 0
        return (torch.from_numpy(s).to(device), torch.from_numpy(t).to(device), torch.from_numpy(m).to(device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", default="jaNemVect1.1"); ap.add_argument("--val-contigs", nargs="*", default=[])
    ap.add_argument("--length", type=int, default=8192); ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--pos-frac", type=float, default=0.5)
    ap.add_argument("--tower", nargs="*", type=int, default=[96, 128, 160, 192]); ap.add_argument("--ch-local", type=int, default=64)
    ap.add_argument("--out", default="epic/runs/dev"); ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--suspect", default=None); ap.add_argument("--stitch", type=int, default=1)
    ap.add_argument("--spacer", type=int, default=512); ap.add_argument("--edge", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sparse-targets", action="store_true")
    ap.add_argument("--init-from", default=None, help="checkpoint (same architecture) to initialise from, e.g. another species")
    ap.add_argument("--freeze-trunk", action="store_true", help="train only the head (BatchNorm of the trunk in eval mode)")
    ap.add_argument("--reset-head", action="store_true", help="re-initialise the head after loading --init-from")
    ap.add_argument("--drop", type=float, default=0.0); ap.add_argument("--droppath", type=float, default=0.0)
    ap.add_argument("--seqhead", action="store_true"); ap.add_argument("--rezero", action="store_true"); ap.add_argument("--head-blocks", type=int, default=0)
    ap.add_argument("--trunk-lr-mult", type=float, default=1.0, help="trunk lr = lr * this (head and gates keep lr)")
    ap.add_argument("--head-lr-mult", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--nb", action="store_true", help="negative-binomial loss with learnable global dispersion instead of Poisson")
    ap.add_argument("--nb-init", type=float, default=0.1, help="initial dispersion phi")
    ap.add_argument("--disp-head", action="store_true", help="predict a per-position log-dispersion (second head channel) for the NB loss")
    ap.add_argument("--recur", type=int, default=0, help="bidirectional recurrent layer on the last N tower levels"); ap.add_argument("--recur-kind", default="lstm", choices=["lstm", "gru"])
    ap.add_argument("--depth", type=int, default=2, help="residual blocks per tower level (2 = original)")
    ap.add_argument("--prefetch", type=int, default=0, help="batches prepared ahead by a background thread (0 = off)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off); the saved model is the EMA")
    ap.add_argument("--mut-aug", type=float, default=0.0, help="per-base random substitution probability on the input (labels unchanged)")
    ap.add_argument("--hardneg", default=None, help="npy of global-coordinate window centres of mined false positives"); ap.add_argument("--hardneg-frac", type=float, default=0.0, help="fraction of the background (non-positive) windows drawn from --hardneg")
    ap.add_argument("--aux-rnaseq", type=float, default=0.0, help="weight of the auxiliary RNA-seq read-start NB loss (needs <asm>.rn_train.tsv.gz in the sparse dir); adds a 2nd output channel used in training only")
    ap.add_argument("--stem-k", type=int, nargs="+", default=[11], help="first-layer kernel size(s); several = multi-kernel stem (IBIS tip)")
    ap.add_argument("--aux-window", type=float, default=0.0, help="weight of an auxiliary BCE head: 'any initiation within +-aux-window-half positions' (public epic-promoter uses 0.1, +-32)")
    ap.add_argument("--aux-window-half", type=int, default=32)
    ap.add_argument("--aux-sum", type=int, nargs="*", default=[], help="half-widths of auxiliary coarse-scale count heads (MSE on log1p of the read total within +-S positions)")
    ap.add_argument("--aux-sum-w", type=float, default=0.1)
    ap.add_argument("--aux-rep", type=float, default=0.0, help="weight of auxiliary per-replicate csRNA heads (needs <asm>.rep1_train.tsv.gz and rep2_train.tsv.gz in the sparse dir)")
    ap.add_argument("--bce-w", type=float, default=0.0, help="weight of the presence BCE derived from the NB (needs --nb)"); ap.add_argument("--bce-pos", type=float, default=1.0, help="positive-class weight inside the presence BCE")
    ap.add_argument("--mn-w", type=float, default=0.0, help="weight of the ProCapNet-style multinomial profile loss over both strands")
    ap.add_argument("--save-every", type=int, default=2000, help="write <out>/resume.pt (model, optimizer, scheduler, RNG, step) every N steps; a rerun resumes from it")
    ap.add_argument("--stop-after", type=int, default=0, help="testing: exit abruptly after this step (simulated preemption)")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev == "cuda": torch.backends.cudnn.benchmark = True
    plan = []; kinds = []                                           # auxiliary heads, in output-channel order: (type, argument, weight)
    if args.aux_rnaseq > 0: plan.append(("cnt", len(kinds), args.aux_rnaseq)); kinds.append("rn_train")
    if args.aux_rep > 0:
        for kd in ("rep1_train", "rep2_train"): plan.append(("cnt", len(kinds), args.aux_rep)); kinds.append(kd)
    if args.aux_window > 0: plan.append(("win", args.aux_window_half, args.aux_window))
    for S_ in args.aux_sum: plan.append(("sum", S_, args.aux_sum_w))
    args.aux_n = len(plan); args.aux_head = len(plan) > 0
    smp = Sampler2(args.asm, "train", val_contigs=args.val_contigs, rng=args.seed, suspect=args.suspect, sparse_targets=args.sparse_targets, hardneg=args.hardneg, hardneg_frac=args.hardneg_frac, extra=tuple(kinds))
    net = build_net(vars(args)).to(dev); table = code_table(dev)
    for k_, (typ_, _a, _w) in enumerate(plan):
        if typ_ == "sum": net.head[-1].bias.data[1 + k_] = 0.0           # log1p-total regression head: start at the typical target, not at -8
    if args.init_from:
        ck = torch.load(args.init_from, map_location=dev, weights_only=False); ca = ck["args"]
        assert ca["ch_local"] == args.ch_local and tuple(ca["tower"]) == tuple(args.tower), "architecture mismatch for --init-from"
        sd_ = dict(ck["model"]); tgt_sd = net.state_dict()
        for k_, v_ in list(sd_.items()):                       # parent has a 1-channel head, this net a 2-channel (aux) head: copy channel 0, keep the fresh channel 1
            if k_ in tgt_sd and v_.shape != tgt_sd[k_].shape and v_.shape[0] == 1 and tgt_sd[k_].shape[0] > 1 and v_.shape[1:] == tgt_sd[k_].shape[1:]:
                nv_ = tgt_sd[k_].clone(); nv_[:1] = v_; sd_[k_] = nv_
        net.load_state_dict(sd_); print("initialised from", args.init_from, flush=True)
        if args.reset_head:
            fresh = build_net(vars(args)).to(dev); net.head.load_state_dict(fresh.head.state_dict()); print("head re-initialised", flush=True)
    if args.freeze_trunk:
        for n_, p_ in net.named_parameters(): p_.requires_grad = n_.startswith("head.")
        for n_, m_ in net.named_modules():
            if isinstance(m_, torch.nn.BatchNorm1d) and not n_.startswith("head"): m_.eval()
        print("trainable params:", sum(p_.numel() for p_ in net.parameters() if p_.requires_grad), flush=True)
    hp = [p_ for n_, p_ in net.named_parameters() if p_.requires_grad and (n_.startswith("head.") or n_ == "gates")]
    tp = [p_ for n_, p_ in net.named_parameters() if p_.requires_grad and not (n_.startswith("head.") or n_ == "gates")]
    log_phi = torch.nn.Parameter(torch.tensor(float(np.log(args.nb_init)), device=dev))
    if args.nb: hp = hp + [log_phi]
    log_phi_rn = torch.nn.Parameter(torch.tensor(float(np.log(args.nb_init)), device=dev))
    log_phi_sum = torch.nn.Parameter(torch.tensor(float(np.log(args.nb_init)), device=dev))
    if plan: hp = hp + [log_phi_rn, log_phi_sum]; net.return_aux = True
    groups = [dict(params=tp, lr=args.lr * args.trunk_lr_mult), dict(params=hp, lr=args.lr * args.head_lr_mult)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups if g["params"]], total_steps=args.steps, pct_start=0.05)
    import copy
    ema = copy.deepcopy(net.state_dict()) if args.ema > 0 else None
    if args.disp_head: net.return_disp = True
    amp = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float32   # Pascal etc: plain fp32
    c = args.crop; hist = []; skipped = 0; run = None; t0 = time.time(); start = 1; rp = f"{args.out}/resume.pt"
    if os.path.exists(rp):
        st = torch.load(rp, map_location=dev, weights_only=False)
        net.load_state_dict(st["model"]); ema = st.get("ema", ema); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); log_phi.data.fill_(st["log_phi"])
        hist, skipped, run, start = st["hist"], st["skipped"], st["run"], st["step"] + 1
        t0 = time.time() - (hist[-1]["sec"] if hist else 0)
        smp.rng.bit_generator.state = st["np_rng"]; torch.set_rng_state(st["torch_rng"].cpu())
        print(f"RESUMED from step {st['step']} ({rp})", flush=True)
    pf = None
    if args.prefetch > 0:
        import threading, queue
        class _PF:
            def __init__(s):
                s.q = queue.Queue(maxsize=args.prefetch); s.th = threading.Thread(target=s.run, daemon=True); s.th.start()
            def run(s):
                while True: s.q.put(smp.batch2(args.batch, args.length, args.pos_frac, "cpu", args.stitch, args.spacer, args.edge))
            def get(s): return s.q.get()
        pf = _PF()
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))      # vast/spot: save and exit on SIGTERM
    for step in range(start, args.steps + 1):
        if pf is not None:
            codes, tgt, mask = [x.to(dev, non_blocking=True) for x in pf.get()]
        else:
            codes, tgt, mask = smp.batch2(args.batch, args.length, args.pos_frac, dev, args.stitch, args.spacer, args.edge)
        with torch.amp.autocast(dev, dtype=amp, enabled=amp != torch.float32):
            if args.mut_aug > 0:
                mm_ = (torch.rand(codes.shape, device=codes.device) < args.mut_aug) & (codes < 8)
                codes = torch.where(mm_, torch.randint(0, 4, codes.shape, device=codes.device, dtype=codes.dtype) + 4 * (codes >= 4).to(codes.dtype), codes)
            plus, minus = forward_both(net, codes, table); m = mask[:, c:-c]
            if plan: aux_p, aux_m = plus[:, 1:], minus[:, 1:]; plus, minus = plus[:, 0], minus[:, 0]
            if args.disp_head:
                loss = 0.5 * (nb_loss(plus[:, 0, c:-c], tgt[:, 0, c:-c], m, plus[:, 1, c:-c].float()) + nb_loss(minus[:, 0, c:-c], tgt[:, 1, c:-c], m, minus[:, 1, c:-c].float()))
            else:
                lf = (lambda a, b, mm: nb_loss(a, b, mm, log_phi)) if args.nb else poisson_loss
                loss = 0.5 * (lf(plus[:, c:-c], tgt[:, 0, c:-c], m) + lf(minus[:, c:-c], tgt[:, 1, c:-c], m))
                if args.bce_w > 0 and args.nb:
                    loss = loss + args.bce_w * 0.5 * (presence_bce(plus[:, c:-c], tgt[:, 0, c:-c], m, log_phi, args.bce_pos) + presence_bce(minus[:, c:-c], tgt[:, 1, c:-c], m, log_phi, args.bce_pos))
                for k_, (typ_, arg_, w_) in enumerate(plan):
                    ap_, am_ = aux_p[:, k_, c:-c], aux_m[:, k_, c:-c]
                    if typ_ == "cnt":
                        loss = loss + w_ * 0.5 * (nb_loss(ap_, tgt[:, 2 + 2 * arg_, c:-c], m, log_phi_rn) + nb_loss(am_, tgt[:, 3 + 2 * arg_, c:-c], m, log_phi_rn))
                    elif typ_ == "win":
                        yp = torch.nn.functional.max_pool1d((tgt[:, 0:1] > 0).float(), 2 * arg_ + 1, 1, arg_)[:, 0, c:-c]
                        ym = torch.nn.functional.max_pool1d((tgt[:, 1:2] > 0).float(), 2 * arg_ + 1, 1, arg_)[:, 0, c:-c]
                        bce = lambda z_, y_: (torch.nn.functional.binary_cross_entropy_with_logits(z_.float(), y_, reduction="none") * m).sum() / m.sum().clamp(min=1.0)
                        loss = loss + w_ * 0.5 * (bce(ap_, yp) + bce(am_, ym))
                    else:
                        k2 = 2 * arg_ + 1; sp = torch.log1p(torch.nn.functional.avg_pool1d(tgt[:, 0:1], k2, 1, arg_)[:, 0, c:-c] * k2); sm = torch.log1p(torch.nn.functional.avg_pool1d(tgt[:, 1:2], k2, 1, arg_)[:, 0, c:-c] * k2)
                        mse = lambda z_, y_: (((z_.float() - y_) ** 2) * m).sum() / m.sum().clamp(min=1.0)      # regression on log1p(window total): heavy-tailed totals would swamp an NB loss
                        loss = loss + w_ * 0.5 * (mse(ap_, sp) + mse(am_, sm))
                if args.mn_w > 0:
                    loss = loss + args.mn_w * multinomial_loss(plus[:, c:-c], minus[:, c:-c], tgt[:, 0, c:-c], tgt[:, 1, c:-c], m)
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(gn): opt.step()
            else: skipped += 1
        else: skipped += 1; gn = torch.tensor(0.0)
        lv = float(loss.detach()); run = lv if run is None else 0.99 * run + 0.01 * lv; sched.step()
        if ema is not None:
            with torch.no_grad():
                d_ = min(args.ema, (1 + step) / (10 + step))
                for k_, v_ in net.state_dict().items():
                    if v_.dtype.is_floating_point: ema[k_].mul_(d_).add_(v_.detach(), alpha=1 - d_)
                    else: ema[k_].copy_(v_)
        if step % args.log_every == 0 or step == 1:
            hist.append(dict(step=step, loss=round(run, 5), grad_norm=round(float(gn), 3), skipped=skipped, sec=round(time.time() - t0, 1)))
            print(json.dumps(hist[-1]), flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            torch.save(dict(model=net.state_dict(), ema=ema, opt=opt.state_dict(), sched=sched.state_dict(), log_phi=float(log_phi.detach()), hist=hist, skipped=skipped, run=run,
                            step=step, np_rng=smp.rng.bit_generator.state, torch_rng=torch.get_rng_state()), rp + ".tmp"); os.replace(rp + ".tmp", rp)
        if stop["flag"]:
            torch.save(dict(model=net.state_dict(), ema=ema, opt=opt.state_dict(), sched=sched.state_dict(), log_phi=float(log_phi.detach()), hist=hist, skipped=skipped, run=run,
                            step=step, np_rng=smp.rng.bit_generator.state, torch_rng=torch.get_rng_state()), rp + ".tmp"); os.replace(rp + ".tmp", rp)
            print(f"SIGTERM: saved resume.pt at step {step}", flush=True); os._exit(143)
        if args.stop_after and step == args.stop_after: print("SIMULATED PREEMPTION", flush=True); os._exit(3)
    torch.save(dict(model=(ema if ema is not None else net.state_dict()), args=vars(args), log_phi=float(log_phi.detach())), f"{args.out}/ckpt.pt")
    json.dump(hist, open(f"{args.out}/hist.json", "w")); print("DONE", args.out, flush=True)
    if os.path.exists(rp): os.remove(rp)

if __name__ == "__main__":
    main()
