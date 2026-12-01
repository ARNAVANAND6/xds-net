"""Final analyses for frozen runs: CIs, seed mean/SD, pooled CV, paired tests, calibration, selective prediction.
usage: python 07_final_analysis.py"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from xdsnet import metrics as M
SEL = json.loads((ROOT / 'configs/selection.json').read_text())   # {"models": {"label": ["run_seed42", ...]}, "cv": {...}}
df = pd.read_csv(ROOT / 'splits/images.csv')
lab, sub = df.label.to_numpy(), df.subject.to_numpy()
KEYS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'mcc', 'macro_auc', 'macro_pr_auc']
out = {}


def load(run, part):
    z = np.load(ROOT / 'results/runs' / run / f'pred_{part}.npz')
    return z['idx'], z['logits']


def subj(run, part, T=1., how='mean'):
    idx, z = load(run, part)
    s, y, p = M.aggregate(sub[idx], lab[idx], M.softmax(z / T), how)
    return s, y, p


def fit_T(run):
    """Temperature fitted on validation slices only (subject labels)."""
    idx, z = load(run, 'val')
    y = lab[idx]
    f = lambda t: -np.mean(np.log(M.softmax(z / t)[np.arange(len(y)), y] + 1e-12))
    return float(minimize_scalar(f, bounds=(.2, 10), method='bounded').x)


rows = []
for name, runs in SEL['models'].items():
    for lv, tr in (('4class', lambda y, p: (y, p)), ('3class', lambda y, p: (np.minimum(y, 2), M.merge3(p))),
                   ('binary', lambda y, p: ((y > 0).astype(int), M.merge2(p)))):
        per = []
        for r in runs:
            _, y, p = subj(r, 'test')
            per.append(M.evaluate(*tr(y, p)))
        d = pd.DataFrame(per)
        rows.append(dict(model=name, level=f'subject_{lv}', seeds=len(runs),
                         **{k: f'{d[k].mean():.3f}+-{d[k].std(ddof=1) if len(d) > 1 else float("nan"):.3f}' for k in KEYS + [c for c in d if c.startswith('recall_')]}))
    for r in runs[:1]:
        _, y, p = subj(r, 'test')
        ci = M.bootstrap(np.minimum(y, 2), M.merge3(p))
        rows.append(dict(model=name, level='subject_3class_CI95(seed42)', **{k: f'[{a:.3f},{b:.3f}]' for k, (a, b) in ci.items()}))
        idx, z = load(r, 'test')
        t = fit_T(r)
        for lvl, T in (('raw', 1.), ('temp', t)):
            p3 = M.merge3(M.softmax(z / T)); ys3 = np.minimum(lab[idx], 2)
            s, ysub, ps = subj(r, 'test', T)
            rows.append(dict(model=name, level=f'calibration_{lvl}', T=round(T, 3), ECE_slice=M.ece(ys3, p3), ECE_subject=M.ece(np.minimum(ysub, 2), M.merge3(ps)),
                             brier_slice=M.brier(ys3, p3)))
        # selective prediction: subject confidence vs error (3-class)
        p3 = M.merge3(ps); conf = p3.max(1); err = p3.argmax(1) != np.minimum(ysub, 2)
        o = np.argsort(-conf)
        rows.append(dict(model=name, level='risk_coverage', **{f'risk@{c}': float(err[o[:max(1, int(round(c * len(o))))]].mean()) for c in (.5, .7, .8, .9, 1.)}))
pd.DataFrame(rows).to_csv(ROOT / 'results/final_summary.csv', index=False)

# cross-validation: pooled out-of-fold, subject level
cv = []
for name, prefix in SEL.get('cv', {}).items():
    S, Y, P = [], [], []
    for f in range(5):
        s, y, p = subj(f'{prefix}{f}', 'test')
        S += list(s); Y += list(y); P.append(p)
    Y, P = np.array(Y), np.vstack(P)
    for lv, (yy, pp) in {'4class': (Y, P), '3class': (np.minimum(Y, 2), M.merge3(P)), 'binary': ((Y > 0).astype(int), M.merge2(P))}.items():
        m = M.evaluate(yy, pp); ci = M.bootstrap(yy, pp)
        cv.append(dict(model=name, level=lv, n=len(yy), **{k: round(m[k], 4) for k in KEYS}, **{f'recall_{c}': round(m[f'recall_{c}'], 4) for c in np.unique(yy)},
                       **{f'{k}_ci': f'[{a:.3f},{b:.3f}]' for k, (a, b) in ci.items()}))
    out[name + '_cv_pred'] = dict(subject=S, y=Y.tolist(), p=P.round(5).tolist())
pd.DataFrame(cv).to_csv(ROOT / 'results/cv_summary.csv', index=False)

# paired McNemar (exact) on seed-42 subject predictions, 3-class correctness
pair = []
names = list(SEL['models'])
for a in names[1:]:
    ya = subj(SEL['models'][names[0]][0], 'test'); yb = subj(SEL['models'][a][0], 'test')
    assert (ya[0] == yb[0]).all()
    ca = M.merge3(ya[2]).argmax(1) == np.minimum(ya[1], 2); cb = M.merge3(yb[2]).argmax(1) == np.minimum(yb[1], 2)
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    pair.append(dict(ref=names[0], model=a, ref_only_correct=n10, model_only_correct=n01,
                     p=binomtest(min(n01, n10), n01 + n10, .5).pvalue if n01 + n10 else 1.))
pd.DataFrame(pair).to_csv(ROOT / 'results/mcnemar.csv', index=False)
json.dump(out, open(ROOT / 'results/cv_predictions.json', 'w'))
print(open(ROOT / 'results/final_summary.csv').read())
print(open(ROOT / 'results/cv_summary.csv').read())
print(open(ROOT / 'results/mcnemar.csv').read())
