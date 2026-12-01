"""Collect results. `python 06_collect.py val` (default) shows VALIDATION only, for model selection.
`python 06_collect.py final` adds test metrics; run it once, after the selection is frozen in configs/selection.json."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from xdsnet import metrics as M

mode = sys.argv[1] if len(sys.argv) > 1 else 'val'
if mode == 'final':
    assert (ROOT / 'configs/selection.json').exists(), 'freeze configs/selection.json before looking at test results'
df = pd.read_csv(ROOT / 'splits/images.csv')
lab, sub = df.label.to_numpy(), df.subject.to_numpy()
rows = []
for d in sorted((ROOT / 'results/runs').iterdir()):
    if not (d / 'metrics.json').exists():
        continue
    r = json.loads((d / 'metrics.json').read_text())
    base = dict(run=d.name, params=r['params'], train_min=r['train_sec'] / 60, ms_img=r['val_ms_per_image'])
    for part in ('val', 'test')[:1 if mode == 'val' else 2]:
        f = d / f'pred_{part}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        idx, p = z['idx'], M.softmax(z['logits'])
        y = lab[idx]
        sl = M.evaluate(y, p)
        o = dict(base, part=part, level='slice', **sl)
        rows.append(o)
        for how in ('mean', 'vote'):
            _, ys, ps = M.aggregate(sub[idx], y, p, how)
            rows.append(dict(base, part=part, level=f'subject_{how}', **M.evaluate(ys, ps)))
        # 3-class and binary collapses at subject level, mean aggregation
        _, ys, ps = M.aggregate(sub[idx], y, p)
        rows.append(dict(base, part=part, level='subject_3class', **M.evaluate(np.minimum(ys, 2), M.merge3(ps))))
        rows.append(dict(base, part=part, level='subject_binary', **M.evaluate((ys > 0).astype(int), M.merge2(ps))))
out = pd.DataFrame(rows)
(ROOT / 'results' / f'all_metrics_{mode}.csv').write_text(out.to_csv(index=False))
cols = ['run', 'part', 'level', 'accuracy', 'balanced_accuracy', 'macro_f1', 'mcc', 'macro_auc', 'recall_0', 'recall_1', 'recall_2']
for lv in ('slice', 'subject_mean', 'subject_3class'):
    t = out[out.level == lv][[c for c in cols if c in out]]
    print(f'\n== {lv}')
    print(t.round(3).to_string(index=False))
