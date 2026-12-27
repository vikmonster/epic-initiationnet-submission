#!/usr/bin/env python3
"""Babysit ONE vast.ai instance (never touches other instances on the shared account).
  vast_watch.py --id 12345 [--cap 3.0] [--poll 300] [--idle-min 15] [--dry-run]
Each poll: (1) if the instance is stopped/exited (interruptible preemption) -> `vastai start instance` (training resumes from resume.pt via the on-start queue);
(2) if the host is unreachable for > --dead-min minutes -> log loudly (and destroy with --destroy-dead);
(3) estimated spend (dph x hours since first seen + stored time) >= --cap -> destroy;
(4) the remote queue (/root/EPIC/vast_queue.log) says 'queue empty' for > --idle-min minutes -> post_process pulls results, then destroy.
(5) every --pull-min minutes copy the newest resume.pt files to results/vast_resume/ (host-loss insurance).
Spend is only an estimate; check `vastai show user` too."""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
V = os.path.expanduser('~/.venvs/vastai/bin/vastai')
ap = argparse.ArgumentParser(); ap.add_argument('--id', type=int, required=True); ap.add_argument('--cap', type=float, default=3.0)
ap.add_argument('--poll', type=int, default=300); ap.add_argument('--idle-min', type=int, default=15); ap.add_argument('--dead-min', type=int, default=30)
ap.add_argument('--pull-min', type=int, default=0, help='0 = never pull resume checkpoints (a slow pull blocked the loop)'); ap.add_argument('--destroy-dead', action='store_true'); ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--once', action='store_true'); ap.add_argument('--host', default='vast', help='ssh alias of the instance'); a = ap.parse_args()
log = lambda m: print(time.strftime('%F %T'), m, flush=True)
def vast(*args, inp=None):
    return subprocess.run([V, *args], capture_output=True, text=True, input=inp, timeout=120)
def info():
    r = vast('show', 'instances', '--raw')
    try: return next((x for x in json.loads(r.stdout) if x['id'] == a.id), None)
    except Exception: return None
def ssh(cmd, t=40):
    try: r = subprocess.run(['ssh', '-o', 'ConnectTimeout=15', '-o', 'BatchMode=yes', a.host, cmd], capture_output=True, text=True, timeout=t); return r.returncode, r.stdout
    except subprocess.TimeoutExpired: return 255, ''
spent_path = os.path.expanduser(f'~/EPIC_work/results/vast_watch_{a.id}.json')
st = json.load(open(spent_path)) if os.path.exists(spent_path) else dict(spent=0.0, last=time.time(), unreach=None, idle=None, pulled=0)
while True:
  try:
      now = time.time(); i = info()
      if i is None:
          rc_, _o = ssh('echo alive', 25)
          if rc_ == 0: log('instance not listed by the API but ssh works: treating as alive'); time.sleep(60); continue
          misses = st.get('misses', 0) + 1; st['misses'] = misses; log(f'instance not listed and ssh failing ({misses}/10)')
          if misses >= 10: log('instance gone'); break
          time.sleep(60); continue
      st['misses'] = 0
      dph = i.get('dph_total', 0.0)
      if i.get('actual_status') == 'running': st['spent'] += dph * (now - st['last']) / 3600     # only count running time
      st['last'] = now
      s = i.get('actual_status'); log(f'status={s} dph={dph:.3f} est_spent=${st["spent"]:.2f} (cap ${a.cap})')
      action = None
      if st['spent'] >= a.cap: action = 'destroy:cap'
      elif s in ('exited', 'stopped'): action = 'start'
      elif s == 'running':
          rc, out = ssh('tail -n 1 /root/EPIC/vast_queue.log; echo TRAINING=$(pgrep -fc "[t]rain2.py|[t]rain_ms.py|[p]redict.py|[e]val_stream|[m]ake_submission2|[f]inal_species")')
          if rc != 0:
              st['unreach'] = st['unreach'] or now
              if now - st['unreach'] > a.dead_min * 60: log('HOST UNREACHABLE too long'); action = 'destroy:dead' if a.destroy_dead else None
          else:
              st['unreach'] = None
              if 'empty' in out.split('TRAINING=')[0] and out.strip().endswith('TRAINING=0'):
                  st['idle'] = st['idle'] or now
                  if now - st['idle'] > a.idle_min * 60: action = 'destroy:idle'
              else: st['idle'] = None
              try:
                  from epicq_common import post_vast_locked; post_vast_locked(log)       # pull+ship+eval every finished run as it appears
              except Exception as e: log(f'post_vast failed: {e!r}')
              if a.pull_min and now - st['pulled'] > a.pull_min * 60:
                  os.makedirs(os.path.expanduser('~/EPIC_work/results/vast_resume'), exist_ok=True)
                  rc, lst = ssh('ls /root/EPIC/work/epic/runs/*/resume.pt /root/EPIC/work/epic/runs/*_resume.pt 2>/dev/null')
                  for p in lst.split():
                      name = p.split('/')[-2] if p.endswith('/resume.pt') else os.path.basename(p)[:-3]
                      if not a.dry_run:
                          with open(os.path.expanduser(f'~/EPIC_work/results/vast_resume/{name}.pt'), 'wb') as fh:
                              try: subprocess.run(['ssh', a.host, f'cat {p}'], stdout=fh, timeout=600)
                              except Exception as e: log(f'pull failed {e!r}')
                      log(f'pulled resume checkpoint {name}')
                  st['pulled'] = now
      if action:
          log(f'ACTION {action}' + (' (dry-run)' if a.dry_run else ''))
          if not a.dry_run:
              if action == 'start': vast('start', 'instance', str(a.id))
              elif action.startswith('destroy'):
                  if action == 'destroy:idle':
                      try:
                          from epicq_common import post_vast_locked; post_vast_locked(log)       # pull finished runs before the instance disappears
                      except Exception as e: log(f'post_vast failed: {e!r}')
                      try:
                          from epicq_common import vast_unshipped
                          left = vast_unshipped(a.host)
                      except Exception as e: left = None; log(f'unshipped check failed: {e!r}')
                      if left is None or left:
                          log(f'NOT destroying: unshipped/unreadable results on the box: {left} (lab hosts unreachable?) - will retry next poll')
                          st['idle'] = None; json.dump(st, open(spent_path, 'w')); time.sleep(a.poll); continue
                  vast('destroy', 'instance', str(a.id), inp='y\n'); log('destroyed'); json.dump(st, open(spent_path, 'w')); break
      json.dump(st, open(spent_path, 'w'))
      if a.once: break
      time.sleep(a.poll)
  except Exception as ex:
    log(f'watcher error (continuing): {ex!r}'); time.sleep(a.poll)
