"""Slice- and subject-level metrics, aggregation, bootstrap CIs, calibration."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef,
                             roc_auc_score, average_precision_score)
NAMES = ['ND', 'VMD', 'MD', 'ModD']


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def merge3(p):  # ND, VMD, CDR>=1 (Mild + Moderate)
    return np.column_stack([p[:, 0], p[:, 1], p[:, 2] + p[:, 3]])


def merge2(p):  # ND vs any dementia
    return np.column_stack([p[:, 0], p[:, 1:].sum(1)])


def evaluate(y, p, pred=None):
    """Macro metrics are over classes PRESENT in y (Moderate may be absent)."""
    pred = p.argmax(1) if pred is None else pred
    lab = np.unique(y)
    kw = dict(labels=lab, zero_division=0)
    rec = recall_score(y, pred, average='macro', **kw)
    o = dict(n=len(y), accuracy=accuracy_score(y, pred), balanced_accuracy=rec, macro_recall=rec,
             macro_precision=precision_score(y, pred, average='macro', **kw),
             macro_f1=f1_score(y, pred, average='macro', **kw),
             weighted_f1=f1_score(y, pred, average='weighted', **kw), mcc=matthews_corrcoef(y, pred))
    au, ap = [], []
    for c in lab:
        b, q = y == c, pred == c
        o[f'recall_{c}'] = recall_score(b, q, zero_division=0)
        o[f'precision_{c}'] = precision_score(b, q, zero_division=0)
        o[f'f1_{c}'] = f1_score(b, q, zero_division=0)
        if 0 < b.sum() < len(b):
            o[f'auc_{c}'] = roc_auc_score(b, p[:, c])
            o[f'ap_{c}'] = average_precision_score(b, p[:, c])
            au.append(o[f'auc_{c}'])
            ap.append(o[f'ap_{c}'])
    o['macro_auc'], o['macro_pr_auc'] = np.mean(au), np.mean(ap)
    return o


def aggregate(subject, y, p, how='mean'):
    """how='mean': average probability; 'vote': majority vote (vote shares)."""
    k = p.shape[1]
    v = p if how == 'mean' else np.eye(k)[p.argmax(1)]
    d = pd.DataFrame(v)
    d['s'], d['y'] = np.asarray(subject), np.asarray(y)
    ps = d.groupby('s')[list(range(k))].mean()
    return ps.index.to_numpy(), d.groupby('s').y.first().to_numpy(), ps.to_numpy()


def ece(y, p, bins=10):
    conf, ok, e = p.max(1), p.argmax(1) == y, 0.
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def brier(y, p):
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def bootstrap(y, p, fn=evaluate, keys=('accuracy', 'macro_f1', 'balanced_accuracy', 'mcc', 'macro_auc'), B=2000, seed=0):
    """Stratified bootstrap over SUBJECTS (rows of y/p must be subject-level)."""
    rng, r = np.random.default_rng(seed), []
    idx = [np.where(y == c)[0] for c in np.unique(y)]
    for _ in range(B):
        s = np.concatenate([rng.choice(i, len(i)) for i in idx])
        m = fn(y[s], p[s])
        r.append([m[k] for k in keys])
    q = np.percentile(r, [2.5, 97.5], axis=0)
    return {k: (q[0, i], q[1, i]) for i, k in enumerate(keys)}
