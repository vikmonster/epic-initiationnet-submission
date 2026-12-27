"""Zero-shot ProCapNet (human K562 PRO-cap) vs our dogfish model on the SAME held-out positions.
modes:  ours   (main venv, GPU): predict our ensemble on a whitelist region -> npz
        procap (venv_pc, CPU)  : predict ProCapNet on the same region   -> npz
        score  (any venv)      : AUPRC/Spearman of ours, procap and the rank-average at alpha .7
region = first intervals of a held-out contig's whitelist until LIM bp."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.expanduser('~/EPIC/work/epic/code'))
mode, asm, contig, lim = sys.argv[1], sys.argv[2], sys.argv[3], int(float(sys.argv[4])); out = sys.argv[5]
CK = sys.argv[6:]
import epicdata as ed
A = ed.Assembly(asm); w = A.wl('train'); total = w['total']; c = A.meta['contigs'][contig]; off = c['off']
sel = np.nonzero(w['contig'] == contig)[0]; sel = sel[np.argsort(w['start'][sel])]
iv, tot = [], 0
for j in sel:
    s, e, o = int(w['start'][j]), int(w['end'][j]), int(w['toff'][j])
    iv.append((s, e, o)); tot += e - s
    if tot >= lim: break
lo, hi = min(i[0] for i in iv), max(i[1] for i in iv)
def span_to_template(pred):          # pred: (2, hi-lo) -> flat vectors over region intervals (plus then minus), keep mask, labels
    pass
def labels():
    import pandas as pd
    sp = pd.read_csv(f"epic/sparse/{asm}.cs_train.tsv.gz", sep="\t", header=None, names=["idx", "n"], dtype={"idx": np.int64, "n": np.int32})
    idx, n = sp.idx.values, sp.n.values; o_ = np.argsort(idx, kind='stable'); return idx[o_], n[o_]
if mode == 'ours':
    import torch
    from model import build_net, code_table, encode, rc
    dev = 'cuda'; nets = []
    for ck_ in CK:
        ck = torch.load(ck_, map_location='cpu', weights_only=False); net = build_net(ck['args']); net.load_state_dict(ck['model']); nets.append(net.to(dev).eval())
    table = code_table(dev); L, crop = 8192, 512; step = L - 2 * crop; ln = hi - lo
    pred = np.zeros((2, ln), np.float32)
    with torch.no_grad():
        for s0 in range(-crop, ln - crop, step * 16):
            starts = [s0 + k * step for k in range(16) if s0 + k * step < ln - crop]
            buf = np.full((len(starts), L), 8, np.uint8)
            for i, s in enumerate(starts):
                a, b = max(s, 0), min(s + L, ln); buf[i, a - s:b - s] = A.seq[off + lo + a:off + lo + b]
            codes = torch.from_numpy(buf).to(dev); lp = lm = 0
            for net in nets:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    x = encode(codes, table); lp = lp + net(x).float(); lm = lm + net(rc(x)).flip(-1).float()
            lp = (lp / len(nets))[:, crop:L - crop].cpu().numpy(); lm = (lm / len(nets))[:, crop:L - crop].cpu().numpy()
            for i, s in enumerate(starts):
                a0 = s + crop; e0 = min(a0 + step, ln)
                if e0 > a0: pred[0, a0:e0] = lp[i, :e0 - a0]; pred[1, a0:e0] = lm[i, :e0 - a0]
    np.savez(out, pred=pred, lo=lo, hi=hi)
elif mode == 'procap':
    import torch, time
    torch.set_num_threads(int(os.environ.get('NT', '12')))
    from multimolecule import DnaTokenizer, ProCapNetForProfilePrediction
    m = ProCapNetForProfilePrediction.from_pretrained('multimolecule/procapnet').eval(); tok = DnaTokenizer.from_pretrained('multimolecule/procapnet')
    ln = hi - lo; pred = np.full((2, ln), -20.0, np.float32); letters = np.array(list('ACGTACGTN'))
    starts = list(range(-557, ln - 443, 1000)); t0 = time.time(); B = 24
    with torch.no_grad():
        for b0 in range(0, len(starts), B):
            seqs = []
            for s in starts[b0:b0 + B]:
                buf = np.full(2114, 8, np.uint8); a, b = max(s, 0), min(s + 2114, ln); buf[a - s:b - s] = A.seq[off + lo + a:off + lo + b]; seqs.append(''.join(letters[buf]))
            ids = tok(seqs, return_tensors='pt'); o = m(**ids)
            prof = torch.log_softmax(o['profile_logits'].reshape(len(seqs), -1), -1).reshape(len(seqs), 1000, 2); cnt = o['count_logits'].reshape(-1, 1, 1)
            lr = (cnt + prof).numpy()
            for i, s in enumerate(starts[b0:b0 + B]):
                a = s + 557; e = a + 1000; a2, e2 = max(a, 0), min(e, ln)
                if e2 > a2: pred[0, a2:e2] = lr[i, a2 - a:e2 - a, 0]; pred[1, a2:e2] = lr[i, a2 - a:e2 - a, 1]
            if (b0 // B) % 20 == 0: print(f'{b0}/{len(starts)} windows {time.time() - t0:.0f}s', flush=True)
    np.savez(out, pred=pred, lo=lo, hi=hi)
elif mode == 'ft':
    import torch, time
    sys.path.insert(0, os.path.expanduser('~/EPIC/solution_code/code')); from procapnet import ProCapNetTorch, onehot
    ck = torch.load(CK[0], map_location='cpu', weights_only=False); net = ProCapNetTorch(); net.load_state_dict(ck['net']); net = net.cuda().eval()
    ln = hi - lo; pred = np.full((2, ln), -20.0, np.float32); starts = list(range(-557, ln - 443, 1000)); t0 = time.time(); B = 48
    with torch.no_grad():
        for b0 in range(0, len(starts), B):
            buf = np.full((len(starts[b0:b0 + B]), 2114), 8, np.uint8)
            for i, s in enumerate(starts[b0:b0 + B]):
                a, b = max(s, 0), min(s + 2114, ln); buf[i, a - s:b - s] = A.seq[off + lo + a:off + lo + b]
            lr = net.lograte(onehot(torch.from_numpy(buf).cuda())).cpu().numpy()
            for i, s in enumerate(starts[b0:b0 + B]):
                a = s + 557; e = a + 1000; a2, e2 = max(a, 0), min(e, ln)
                if e2 > a2: pred[0, a2:e2] = lr[i, 0, a2 - a:e2 - a]; pred[1, a2:e2] = lr[i, 1, a2 - a:e2 - a]
            if (b0 // B) % 40 == 0: print(f'{b0}/{len(starts)} windows {time.time() - t0:.0f}s', flush=True)
    np.savez(out, pred=pred, lo=lo, hi=hi)
elif mode == 'score':
    import fastscore as fs
    from scipy.stats import rankdata
    a_ = np.load(out + '_ours.npz')['pred']; b_ = np.load(out + '_procap.npz')['pred']; sp_idx, sp_n = labels()
    ys, X = [], [[], [], []]
    for strand in (0, 1):
        for (s, e, o) in iv:
            keep = np.asarray(A.seq[off + s:off + e]) != 8; base = strand * total + o; l_, h_ = np.searchsorted(sp_idx, [base, base + (e - s)]); y = np.zeros(e - s, np.int32)
            if h_ > l_: y[sp_idx[l_:h_] - base] = sp_n[l_:h_]
            ys.append(y[keep]); X[0].append(a_[strand, s - lo:e - lo][keep]); X[1].append(b_[strand, s - lo:e - lo][keep])
    y = np.concatenate(ys); xa = np.concatenate(X[0]); xb = np.concatenate(X[1]); n = len(y)
    ra = rankdata(-xa, method='ordinal'); rb = rankdata(-xb, method='ordinal'); rm = (ra + rb) / 2.0
    def lev(rank_like, alpha=0.7):
        o = np.argsort(rank_like, kind='stable'); r = np.arange(1, n + 1, dtype=np.float64); v = np.exp(-alpha * np.log(r)); l = np.empty(n, np.int32); l[o] = np.rint(v * fs.SCALE).astype(np.int32); return l
    print(f'region: {contig} {hi - lo} bp span, {n} scored positions, {int((y > 0).sum())} positives')
    for name, rk in (('our model', ra), ('ProCapNet (2nd array)', rb), ('rank average', rm)):
        l = lev(rk); lab = y > 0; print(f'{name:22s} AUPRC {fs.prauc_from_levels(l, lab):.4f}  Spearman {fs.spearman_dense(l[lab], y[lab]):.4f}')
    print(f'random AUPRC baseline = positive rate {float((y > 0).mean()):.5f}')
