"""Multi-species training: ONE shared encoder (stem + local branch + strided tower + fusion), species-specific decoder heads.

The decoder of each species is the standard 1x1-conv head, so the run writes one ordinary InitiationNet checkpoint per
species (epic/runs/ms_<tag>_<short>/ckpt.pt) that predict.py / eval_lean*.py / make_submission2.py consume unchanged.
Each step draws one species (probabilities uniform or ~sqrt(training bp)), one batch from that species' sampler, runs the
shared trunk on the window and its reverse complement, and the species' own head. BatchNorm statistics are shared.
usage: train_ms.py --asms ASM ASM ... --steps TOTAL --tag NAME [--arch base|wide] [--weights uniform|sqrt]"""
import argparse, copy, json, os, signal, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import InitiationNet, code_table, encode, rc, poisson_loss, nb_loss
from train2 import Sampler2

SHORT = {"jaNemVect1.1": "nema", "ilPloInte3.2": "moth", "cgigas_uk_roslin_v1": "oyster", "Ofas_2.0": "milkweed", "ASM119413v2": "octopus", "sSquSuc5.hap2": "dogfish"}
ARCH = {"base": dict(ch_local=64, tower=(96, 128, 160, 192)), "wide": dict(ch_local=96, tower=(128, 192, 256, 320))}


def trunk(net, x):
    L = x.shape[-1]; h = net.local(net.stem(x)); fused, z = h, h
    for down, blk, up in zip(net.downs, net.blocks, net.ups):
        z = blk(down(z)); fused = fused + F.interpolate(up(z), size=L, mode="linear", align_corners=False)
    return fused


def save_all(net, heads, args, arch, step):
    for s, head in heads.items():
        sd = {k: v for k, v in net.state_dict().items() if not k.startswith("head.")}
        sd.update({f"head.{k}": v for k, v in head.state_dict().items()})
        d = f"epic/runs/ms_{args.tag}_{s}"; os.makedirs(d, exist_ok=True)
        torch.save(dict(model=sd, args=dict(ch_local=arch["ch_local"], tower=list(arch["tower"]), steps=step, multispecies=args.asms, tag=args.tag)), f"{d}/ckpt.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asms", nargs="+", required=True); ap.add_argument("--steps", type=int, required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="base", choices=list(ARCH)); ap.add_argument("--weights", default="uniform", choices=["uniform", "sqrt"])
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--length", type=int, default=8192); ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--pos-frac", type=float, default=0.5); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=4000); ap.add_argument("--save-every", type=int, default=0, help="intermediate per-species ckpts (0 = only at the end)"); ap.add_argument("--resume-every", type=int, default=2000)
    ap.add_argument("--nb", action="store_true", help="negative-binomial loss with a learnable dispersion per species")
    args = ap.parse_args(); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); torch.backends.cudnn.benchmark = dev == "cuda"
    arch = ARCH[args.arch]; hold = json.load(open("epic/runs/holdouts.json")); shorts = [SHORT[a] for a in args.asms]
    samplers, sizes = {}, []
    for i, a in enumerate(args.asms):
        val = hold[a]["tune"] + hold[a]["report"]
        samplers[SHORT[a]] = Sampler2(a, "train", val_contigs=val, rng=args.seed + 17 * i, sparse_targets=True)
        sizes.append(float(samplers[SHORT[a]].pool["train"]["tot"]))
    p = np.ones(len(shorts)) if args.weights == "uniform" else np.sqrt(np.array(sizes)); p = p / p.sum()
    print("species", shorts, "sampling p", np.round(p, 3).tolist(), flush=True)
    net = InitiationNet(ch_local=arch["ch_local"], tower=arch["tower"]).to(dev); table = code_table(dev)
    heads = nn.ModuleDict({s: copy.deepcopy(net.head) for s in shorts}).to(dev)
    del net.head                                   # trunk only; the species heads replace it
    log_phi = nn.ParameterDict({s: nn.Parameter(torch.tensor(float(np.log(0.1)), device=dev)) for s in shorts})
    params = list(net.parameters()) + list(heads.parameters()) + (list(log_phi.parameters()) if args.nb else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    amp = torch.bfloat16 if (dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float32
    c = args.crop; run = {s: None for s in shorts}; cnt = {s: 0 for s in shorts}; skipped = 0; t0 = time.time(); start = 1; rp = f"epic/runs/ms_{args.tag}_resume.pt"
    def save_resume(step):
        torch.save(dict(net=net.state_dict(), heads=heads.state_dict(), log_phi=log_phi.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, run=run, cnt=cnt,
                        skipped=skipped, rng=rng.bit_generator.state, srng={k: v.rng.bit_generator.state for k, v in samplers.items()}, torch_rng=torch.get_rng_state()), rp + ".tmp"); os.replace(rp + ".tmp", rp)
    if os.path.exists(rp):
        st = torch.load(rp, map_location=dev, weights_only=False); net.load_state_dict(st["net"]); heads.load_state_dict(st["heads"]); log_phi.load_state_dict(st["log_phi"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); run, cnt, skipped, start = st["run"], st["cnt"], st["skipped"], st["step"] + 1
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"].cpu())
        for k, v in samplers.items(): v.rng.bit_generator.state = st["srng"][k]
        print(f"RESUMED from step {st['step']}", flush=True)
    stop = {"flag": False}; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    for step in range(start, args.steps + 1):
        s = shorts[int(rng.choice(len(shorts), p=p))]; cnt[s] += 1
        codes, tgt, mask = samplers[s].batch2(args.batch, args.length, args.pos_frac, dev)
        with torch.amp.autocast(dev, dtype=amp, enabled=amp != torch.float32):
            x = encode(codes, table); plus = heads[s](trunk(net, x)).squeeze(1); minus = heads[s](trunk(net, rc(x))).squeeze(1).flip(-1)
            m = mask[:, c:-c]; lf = (lambda a, b, mm: nb_loss(a, b, mm, log_phi[s])) if args.nb else poisson_loss
            loss = 0.5 * (lf(plus[:, c:-c], tgt[:, 0, c:-c], m) + lf(minus[:, c:-c], tgt[:, 1, c:-c], m))
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward(); gn = nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn): opt.step()
            else: skipped += 1
        else: skipped += 1
        sched.step(); lv = float(loss.detach()); run[s] = lv if run[s] is None else 0.98 * run[s] + 0.02 * lv
        if step % args.log_every == 0 or step == 1:
            print(json.dumps(dict(step=step, sec=round(time.time() - t0), skipped=skipped, loss={k: (round(v, 4) if v is not None else None) for k, v in run.items()}, steps_per_species=cnt)), flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps: save_all(net, heads, args, arch, step)
        if step == args.steps: save_all(net, heads, args, arch, step)
        elif (args.resume_every and step % args.resume_every == 0) or stop["flag"]:
            save_resume(step)
            if stop["flag"]: print(f"SIGTERM: saved resume at step {step}", flush=True); os._exit(143)
    print("DONE", [f"epic/runs/ms_{args.tag}_{s}" for s in shorts], flush=True)


if __name__ == "__main__":
    main()
