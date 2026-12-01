"""Subject-level splitting. The subject (OAS1_xxxx) is the unit; MR1/MR2 stay together."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def holdout_split(subj, seed=42):
    """~70/15/15 over subjects within each class. A class with two subjects gets one
    training and one test subject and NO validation subject (Moderate Dementia)."""
    rng, part = np.random.default_rng(seed), {}
    for _, g in subj.groupby('label'):
        s = rng.permutation(sorted(g.subject)); n = len(s)
        n_test = max(1, round(n * .15)); n_val = round(n * .15) if n - n_test >= 2 else 0
        for i, x in enumerate(s):
            part[x] = 'test' if i < n_test else 'val' if i < n_test + n_val else 'train'
    return subj.subject.map(part)


def cv_folds(subj, k=5, seed=42):
    """Stratified k-fold over subjects. The two Moderate subjects fall in different folds."""
    strat = subj.label.to_numpy()
    fold = np.full(len(subj), -1)
    main = np.where(strat < 3)[0]
    for f, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(main, strat[main])):
        fold[main[te]] = f
    for j, i in enumerate(np.where(strat == 3)[0]):
        fold[i] = j
    return fold


def cv_partition(subj, fold, k=5):
    """test = fold, validation = next fold, train = remaining folds."""
    part = np.where(subj.fold == fold, 'test', np.where(subj.fold == (fold + 1) % k, 'val', 'train')).astype(object)
    return pd.Series(part, index=subj.index)


def assert_disjoint(subjects, part):
    subjects, part = np.asarray(subjects), np.asarray(part)
    sets = {p: set(subjects[part == p]) for p in ('train', 'val', 'test')}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not sets[a] & sets[b], f'LEAKAGE: subjects shared by {a} and {b}'
    assert sum(map(len, sets.values())) == len(set(subjects)), 'unassigned subjects'
