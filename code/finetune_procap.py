"""Fine-tune the pretrained human ProCapNet on one species' csRNA data with our per-position negative-binomial loss.
windows of 2114 bp (from the same sampler as train2: pos_frac of them centred on positives), targets = the central 1000 positions of both strands,
prediction = log( softmax(profile, strands+positions) * expm1(count) ). RC augmentation. Resumable (resume.pt). Saves ckpt.pt (state dict + args).
usage: finetune_procap.py --asm A --val-contigs C.. --steps N --out DIR [--init procapnet.safetensors|none] [--batch 32 --lr 1e-4]"""
import argparse, json, os, signal, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train2 import Sampler2
from model import nb_loss
from procapnet import ProCapNetTorch, load_hf_safetensors, onehot

ap = argparse.ArgumentParser()
ap.add_argument("--asm", required=True); ap.add_argument("--val-contigs", nargs="*", default=[]); ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--out", required=True); ap.add_argument("--init", default=os.path.expanduser("~/EPIC/procapnet.safetensors")); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--pos-frac", type=float, default=0.5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save-every", type=int, default=2000); ap.add_argument("--log-every", type=int, default=500); ap.add_argument("--prefetch", type=int, default=3)
ap.add_argument("--freeze-trunk-steps", type=int, default=0, help="train only the heads for this many initial steps")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"
net = ProCapNetTorch()
if a.init != "none": load_hf_safetensors(net, a.init)
net = net.to(dev); log_phi = torch.nn.Parameter(torch.tensor(float(np.log(0.1)), device=dev))
opt = torch.optim.AdamW(list(net.parameters()) + [log_phi], lr=a.lr, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
smp = Sampler2(a.asm, "train", val_contigs=a.val_contigs, rng=a.seed, sparse_targets=True)
L, C0, C1 = 2114, 557, 1557; start = 1; hist = []; run = None; rp = f"{a.out}/resume.pt"; t0 = time.time()
if os.path.exists(rp):
    st = torch.load(rp, map_location=dev, weights_only=False); net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    log_phi.data.fill_(st["log_phi"]); hist, run, start = st["hist"], st["run"], st["step"] + 1; smp.rng.bit_generator.state = st["rng"]; print("RESUMED from", st["step"], flush=True)
stop = {"f": False}; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("f", True))
import threading, queue
q = queue.Queue(maxsize=max(a.prefetch, 1))
def worker():
    while True: q.put(smp.batch2(a.batch, L, a.pos_frac, "cpu"))
if a.prefetch > 0: threading.Thread(target=worker, daemon=True).start()
def save(step, final=False):
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log_phi=float(log_phi.detach()), hist=hist, run=run, step=step, rng=smp.rng.bit_generator.state), rp + ".tmp"); os.replace(rp + ".tmp", rp)
for step in range(start, a.steps + 1):
    codes, tgt, mask = [x.to(dev) for x in (q.get() if a.prefetch > 0 else smp.batch2(a.batch, L, a.pos_frac, "cpu"))]
    flip = torch.rand(codes.shape[0], device=dev) < 0.5                       # reverse-complement augmentation
    comp = torch.where(codes < 8, (3 - codes % 4) + 4 * (codes >= 4).to(codes.dtype), codes)
    codes = torch.where(flip[:, None], comp.flip(-1), codes); tgt = torch.where(flip[:, None, None], tgt[:, [1, 0]].flip(-1), tgt); mask = torch.where(flip[:, None], mask.flip(-1), mask)
    for p_ in net.parameters(): p_.requires_grad = not (step <= a.freeze_trunk_steps and p_ is not net.profile.weight and p_ is not net.profile.bias and p_ is not net.count.weight and p_ is not net.count.bias)
    lr_ = net.lograte(onehot(codes)); t = tgt[:, :, C0:C1]; m = mask[:, None, C0:C1].expand(-1, 2, -1)
    loss = nb_loss(lr_, t, m, log_phi)
    opt.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
    sched.step(); lv = float(loss.detach()); run = lv if run is None else 0.99 * run + 0.01 * lv
    if step % a.log_every == 0 or step == 1:
        hist.append(dict(step=step, loss=round(run, 5), phi=round(float(log_phi.exp()), 4), sec=round(time.time() - t0, 1))); print(json.dumps(hist[-1]), flush=True)
    if (a.save_every and step % a.save_every == 0) or stop["f"]:
        save(step)
        if stop["f"]: print("SIGTERM saved", step, flush=True); os._exit(143)
torch.save(dict(net=net.state_dict(), args=vars(a)), f"{a.out}/ckpt.pt"); print("DONE", a.out, flush=True)
