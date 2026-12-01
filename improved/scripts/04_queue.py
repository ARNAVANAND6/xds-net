"""Run groups, one subprocess per run (isolates GPU memory). Resumable: finished runs are skipped; failures retried.
usage: python 04_queue.py imbalance,arch,..."""
import json, subprocess, sys, time; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
cfgs = json.loads((ROOT / 'configs/experiments.json').read_text())
for g in sys.argv[1].split(','):
    for c in cfgs[g]:
        for attempt in range(1, 4):
            if (ROOT / 'results/runs' / c['name'] / 'metrics.json').exists(): break
            t = time.time()
            r = subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/05_one.py'), json.dumps(c)])
            print(f"\n### {c['name']} attempt {attempt} rc={r.returncode} {(time.time()-t)/60:.1f} min", flush=True)
            if r.returncode: time.sleep(60)
print('\nQUEUE DONE', flush=True)
