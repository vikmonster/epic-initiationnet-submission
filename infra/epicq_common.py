"""Shared pieces for queue_static.py / queue_dynamic.py (EPIC multi-host training dispatch).

Job line format (jobs file, '#' comments):  ASM ARM SEED STEPS [host=<alias>] [prio=<int, higher first>]
  ASM = jaNemVect1.1 | ilPloInte3.2 | cgigas_uk_roslin_v1 | Ofas_2.0 | ASM119413v2 | sSquSuc5.hap2   (or nema/moth/oyster/milkweed/octopus/dogfish)
Hosts run one job at a time through ~/EPIC/queue (worker.sh). CUDA hosts train+evaluate (run_arm.sh); the Mac trains only
(run_train_mac.sh) and `post_process()` then ships its checkpoint to an eval host and queues the evaluation there.
"""
import json, os, subprocess, time, collections

STATE = os.path.expanduser('~/EPIC_work/results/queue_state.json')
ALIAS = dict(nema='jaNemVect1.1', moth='ilPloInte3.2', oyster='cgigas_uk_roslin_v1', milkweed='Ofas_2.0', octopus='ASM119413v2', dogfish='sSquSuc5.hap2')
BIG = {'ASM119413v2', 'sSquSuc5.hap2'}
# training steps/s for the base arm (measured: 3060 96k in 68 min, 1080 96k in ~130 min, M4 96k in ~6.1 h)
SPEED = dict(host_a=23.5, host_b=12.3, host_c=4.4)
CAN = dict(  # which assemblies each host can train (prepared data / RAM)
    host_a={'jaNemVect1.1', 'ilPloInte3.2', 'cgigas_uk_roslin_v1', 'Ofas_2.0', 'ASM119413v2', 'sSquSuc5.hap2'},
    host_b={'ilPloInte3.2', 'cgigas_uk_roslin_v1', 'Ofas_2.0', 'ASM119413v2', 'sSquSuc5.hap2'},
    host_c={'jaNemVect1.1', 'ilPloInte3.2', 'Ofas_2.0'})
HOSTS = list(SPEED)
ARM_COST = dict(wide=1.65, combow=1.75)       # everything else ~1.0x base


class Job(collections.namedtuple('Job', 'asm arm seed steps pin prio', defaults=(0,))):
    @property
    def sfx(self): return '' if self.steps == 24000 else f'_st{self.steps}'
    @property
    def jid(self): return f'{self.asm}_{self.arm}_s{self.seed}{self.sfx}'
    def hours(self, host): return self.steps * ARM_COST.get(self.arm, 1.0) / SPEED[host] / 3600
    def hosts(self): return [h for h in HOSTS if self.asm in CAN[h] and self.pin in (None, h)]


def read_jobs(path):
    jobs = []
    for l in open(path):
        l = l.split('#')[0].split()
        if not l: continue
        pin = next((x.split('=')[1] for x in l if x.startswith('host=')), None)
        prio = next((int(x.split('=')[1]) for x in l if x.startswith('prio=')), 0)
        l = [x for x in l if not x.startswith(('host=', 'prio='))]
        asm = ALIAS.get(l[0], l[0]); j = Job(asm, l[1], int(l[2]), int(l[3]) if len(l) > 3 else 24000, pin, prio)
        if not j.hosts(): raise SystemExit(f'no host can run {j}')
        jobs.append(j)
    return jobs


def ssh(host, cmd, inp=None, timeout=60):
    try:
        r = subprocess.run(['ssh', '-o', 'ConnectTimeout=15', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3', host, cmd], input=inp, capture_output=True, text=isinstance(inp, str) or inp is None, timeout=timeout)
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired:
        return 255, ''   # treated as unreachable by callers


def put(host, path, text):
    return ssh(host, f'cat > {path}', inp=text)[0] == 0


def job_script(job, host):
    runner = 'run_train_mac.sh' if host == 'host_c' else 'run_arm.sh'
    return f'#!/bin/bash\nset -u -o pipefail\nbash ~/EPIC/scripts/{runner} {job.asm} {job.arm} {job.seed} {job.steps}\n'


def fname(job, host, order):
    return f'{order}_{job.asm.split(".")[0].split("_")[0]}_{job.arm}_s{job.seed}{job.sfx}_{host[:4]}.sh'


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(s):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(s, open(STATE + '.tmp', 'w'), indent=1); os.replace(STATE + '.tmp', STATE)


def busy(host):
    """True if the host has anything pending/running. None if unreachable."""
    rc, out = ssh(host, 'ls ~/EPIC/queue/pending ~/EPIC/queue/running 2>/dev/null | grep -c "\\.sh$"')
    return None if rc not in (0, 1) else int((out or '0').strip() or 0) > 0


def backlog(host):
    """Number of jobs pending+running on the host (including ones not dispatched by us)."""
    rc, out = ssh(host, 'ls ~/EPIC/queue/pending ~/EPIC/queue/running 2>/dev/null | grep -c "\\.sh$"')
    return 0 if rc not in (0, 1) else int((out or '0').strip() or 0)


def listing(host):
    rc, out = ssh(host, 'ls ~/EPIC/queue/done; echo ---; ls ~/EPIC/queue/failed')
    if rc != 0: return None, None
    d, f = out.split('---\n') if '---\n' in out else (out, '')
    return set(d.split()), set(f.split())


def mac_run_name(job):   # run directory names
    return f'{job.asm}_{job.arm}_s{job.seed}{job.sfx}'          # on the Mac (run_train_mac.sh)


def eval_host(job): return 'host_a' if job.asm == 'jaNemVect1.1' else 'host_c'


def mac_queue_eval(asm, run, name=None):
    """Queue a streaming evaluation of epic/runs/<run> on the Mac (it must already hold the checkpoint and the genome data)."""
    name = name or run
    return put('host_c', f'~/EPIC/queue/pending/60_eval_{name}.sh',
               f'#!/bin/bash\nset -u -o pipefail\nbash ~/EPIC/scripts/eval_stream_run.sh {asm} {name} {run}\n')


def post_process(state, log=print):
    """(a) Mac-trained jobs: nema -> ship ckpt to host_a (official test-half scorer lives there); other species -> evaluate on the Mac
    with the streaming evaluator.  (b) vast.ai runs -> see post_vast.  Idempotent."""
    for jid, e in list(state.items()):
        if e.get('host') != 'host_c' or e.get('status') != 'assigned': continue
        done, failed = listing('host_c')
        if done is None: return
        if e['file'] in failed: e['status'] = 'failed'; log(f'FAILED on host_c: {jid}'); continue
        if e['file'] not in done: continue
        job = Job(*e['job']); run = mac_run_name(job)
        rc, size = ssh('host_c', f'wc -c < ~/EPIC/work/epic/runs/{run}/ckpt.pt')
        if rc != 0: e['status'] = 'failed'; log(f'no checkpoint for {jid}'); continue
        if job.asm != 'jaNemVect1.1':
            if mac_queue_eval(job.asm, run): e['status'] = 'shipped'; e['eval_host'] = 'host_c'; e['eval_run'] = run; log(f'{jid}: streaming eval queued on host_c')
            continue
        eh = 'host_a'; erun = 'mac_nema_' + f'{job.arm}_s{job.seed}{job.sfx}'
        src = f'~/EPIC/work/epic/runs/{run}'; dst = f'~/EPIC/work/epic/runs/{erun}'
        p1 = subprocess.Popen(['ssh', 'host_c', f'cat {src}/ckpt.pt'], stdout=subprocess.PIPE)
        subprocess.run(['ssh', eh, f'mkdir -p {dst} && cat > {dst}/ckpt.pt'], stdin=p1.stdout); p1.wait()
        rc, got = ssh(eh, f'wc -c < {dst}/ckpt.pt')
        if got.strip() != size.strip(): log(f'ship size mismatch {jid}, will retry'); continue
        put(eh, f'~/EPIC/queue/pending/60_eval_{erun}.sh', f'#!/bin/bash\nset -u -o pipefail\nbash ~/EPIC/scripts/eval_cal_nema.sh epic/runs/{erun}\n')
        e['status'] = 'shipped'; e['eval_host'] = eh; e['eval_run'] = erun; log(f'shipped {jid} -> {eh}:{erun}, eval queued')
    post_vast(state, log)


VAST_HOSTS = ['vast', 'vast2', 'vast3', 'vast4', 'vast5', 'vast6', 'vast7']      # ssh aliases of our rented instances (a missing/destroyed one is skipped silently)
SHORT_ASM = {'moth': 'ilPloInte3.2', 'oyster': 'cgigas_uk_roslin_v1', 'milkweed': 'Ofas_2.0', 'octopus': 'ASM119413v2', 'dogfish': 'sSquSuc5.hap2', 'nema': 'jaNemVect1.1'}


LOCAL_PULL = os.path.expanduser('~/EPIC_work/results/vast_pull')


def _mac_up():
    return ssh('host_c', 'echo ok', timeout=15)[0] == 0


def _pull(host, name, asm, state, log):
    """Copy a finished checkpoint from a rented box. Normally to the Mac (+ queue its streaming eval); if the Mac / home LAN is unreachable, to the laptop
    (results/vast_pull/) and mark it 'local' so the box can be destroyed safely; ship_local() forwards it to the Mac when the LAN is back."""
    src = f'/root/EPIC/work/epic/runs/{name}/ckpt.pt'
    rc1, sz = ssh(host, f'wc -c < {src}')
    if rc1 != 0 or not sz.strip(): log(f'cannot read {name} on {host}'); return False
    if _mac_up():
        dst = f'~/EPIC/work/epic/runs/{name}'
        p1 = subprocess.Popen(['ssh', host, f'cat {src}'], stdout=subprocess.PIPE)
        subprocess.run(['ssh', 'host_c', f'mkdir -p {dst} && cat > {dst}/ckpt.pt'], stdin=p1.stdout); p1.wait()
        rc2, got = ssh('host_c', f'wc -c < {dst}/ckpt.pt')
        if sz.strip() != got.strip(): log(f'vast ship mismatch {name}, will retry'); return False
        if mac_queue_eval(asm, name): state[f'vast:{name}'] = dict(status='shipped', asm=asm, eval_host='host_c'); log(f'vast {host} {name} -> host_c, streaming eval queued'); return True
        return False
    os.makedirs(LOCAL_PULL, exist_ok=True); path = f'{LOCAL_PULL}/{name}.pt'
    with open(path, 'wb') as fh: subprocess.run(['ssh', host, f'cat {src}'], stdout=fh, timeout=900)
    if os.path.getsize(path) != int(sz.strip()): log(f'local pull size mismatch {name}, will retry'); return False
    state[f'vast:{name}'] = dict(status='local', asm=asm, file=path); log(f'LAN unreachable: {name} saved on the laptop ({path}); will ship to the Mac later'); return True


def ship_local(state, log=print):
    """Forward checkpoints that were parked on the laptop to the Mac and queue their evals (when the Mac is reachable)."""
    todo = [(k, v) for k, v in state.items() if k.startswith('vast:') and v.get('status') == 'local']
    if not todo or not _mac_up(): return
    for k, v in todo:
        name = k[5:]; dst = f'~/EPIC/work/epic/runs/{name}'
        with open(v['file'], 'rb') as fh: subprocess.run(['ssh', 'host_c', f'mkdir -p {dst} && cat > {dst}/ckpt.pt'], stdin=fh)
        rc, got = ssh('host_c', f'wc -c < {dst}/ckpt.pt')
        if got.strip() == str(os.path.getsize(v['file'])) and mac_queue_eval(v['asm'], name): v['status'] = 'shipped'; v['eval_host'] = 'host_c'; log(f'local checkpoint {name} -> host_c, eval queued')
        else: log(f'local ship of {name} failed, will retry')


def post_vast(state, log=print):
    """Finished runs on our rented vast.ai instances (END lines in /root/EPIC/vast_queue.log): pull the checkpoint(s), ship to the Mac, queue a streaming eval there.
    Pooled multi-species runs (name ms_<tag>) yield one checkpoint per species head (runs/ms_<tag>_<short>). Silently skipped if an instance is unreachable/destroyed."""
    ship_local(state, log)
    for host in VAST_HOSTS:
        rc, out = ssh(host, 'cat /root/EPIC/vast_queue.log 2>/dev/null | grep " END "', timeout=40)
        if rc != 0 or not out: continue
        for line in out.splitlines():
            p = line.split(); name = p[p.index('END') + 1]
            if f'vast:{name}' in state or not line.strip().endswith('EXIT 0'): continue
            if name.startswith('ms_'):
                rc2, lst = ssh(host, f'ls -d /root/EPIC/work/epic/runs/{name}_*/ 2>/dev/null')
                ok = True
                for d in lst.split():
                    sub = d.rstrip('/').split('/')[-1]; short = sub[len(name) + 1:]
                    if short in SHORT_ASM and f'vast:{sub}' not in state: ok = _pull(host, sub, SHORT_ASM[short], state, log) and ok
                if ok: state[f'vast:{name}'] = dict(status='shipped', pooled=True)
                continue
            asm = next((x for x in ALIAS.values() if name.startswith(x)), None)
            if asm is not None: _pull(host, name, asm, state, log)


def post_vast_locked(log=print):
    """post_vast under a file lock (several watchers/dispatchers may run); loads and saves the shared queue state."""
    import fcntl
    with open(STATE + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        s = load_state(); post_vast(s, log); save_state(s)


def vast_unshipped(host):
    """Names of finished runs on a rented box (END ... EXIT 0 in its queue log) that have NOT been shipped to the lab yet (per the shared state file).
    Returns None if the box cannot be read. Used to stop a watcher from destroying a box that still holds unshipped checkpoints."""
    rc, out = ssh(host, 'cat /root/EPIC/vast_queue.log 2>/dev/null | grep " END "', timeout=40)
    if rc != 0: return None
    st = load_state(); miss = []
    for line in out.splitlines():
        p = line.split(); name = p[p.index('END') + 1]
        if line.strip().endswith('EXIT 0') and f'vast:{name}' not in st:
            if name.startswith('ms_'):
                if f'vast:{name}' not in st: miss.append(name)
            else: miss.append(name)
    return miss
