import sys, hashlib; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pandas as pd
from xdsnet.indexing import build_index
from xdsnet.splitting import *
df = build_index(ROOT.parent / 'Data')
subj = df.groupby('subject').agg(label=('label', 'first'), class_name=('class_name', 'first'), images=('path', 'size'),
        sessions=('session', 'nunique'), scans=('path', lambda p: p.str.rsplit('_', n=1).str[0].nunique())).reset_index()
subj['holdout'] = holdout_split(subj); subj['fold'] = cv_folds(subj)
assert_disjoint(subj.subject, subj.holdout)
for f in range(5): assert_disjoint(subj.subject, cv_partition(subj, f))
df = df.merge(subj[['subject', 'holdout', 'fold']], on='subject')
assert_disjoint(df.subject, df.holdout); assert len(df) == 86437
out = ROOT / 'splits'; df.to_csv(out / 'images.csv', index=False); subj.to_csv(out / 'subjects.csv', index=False)
order = ['train', 'val', 'test']
def tab(d, col): return pd.crosstab(d.class_name, d[col]).reindex(columns=[c for c in order if c in set(d[col])] if col == 'holdout' else None)
rep = ['SUBJECT LEVEL - hold-out', tab(subj, 'holdout').to_string(), '\nIMAGE LEVEL - hold-out', tab(df, 'holdout').to_string(),
       '\nSUBJECT LEVEL - 5-fold CV (test fold)', tab(subj, 'fold').to_string(), '\nIMAGE LEVEL - 5-fold', tab(df, 'fold').to_string(),
       '\nScans/sessions', subj.groupby('class_name')[['images', 'scans', 'sessions']].sum().to_string(),
       '\nOverlap assertions: PASSED (hold-out and all 5 folds)',
       'sha256 subjects.csv ' + hashlib.sha256((out / 'subjects.csv').read_bytes()).hexdigest()]
(out / 'split_report.txt').write_text('\n'.join(rep)); print('\n'.join(rep))
