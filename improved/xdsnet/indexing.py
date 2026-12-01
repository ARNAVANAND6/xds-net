"""Dataset indexing: parses OASIS-1 identifiers from file names. Read-only on Data/."""
import re
from pathlib import Path
import pandas as pd

CLASSES = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']  # ordinal (CDR 0, 0.5, 1, 2)
PATTERN = re.compile(r'^(OAS1_\d{4})_(MR\d+)_(mpr-\d+)_(\d+)\.jpg$')


def build_index(data_dir):
    rows, bad = [], []
    for label, name in enumerate(CLASSES):
        for p in sorted((Path(data_dir) / name).iterdir()):
            m = PATTERN.match(p.name)
            if not m:
                bad.append(str(p)); continue
            subject, session, mpr, sl = m.groups()
            rows.append((f'{name}/{p.name}', subject, session, mpr, int(sl), label, name))
    if bad:
        raise ValueError(f'{len(bad)} files lack a parseable subject ID, e.g. {bad[:3]}')
    df = pd.DataFrame(rows, columns=['path', 'subject', 'session', 'mpr', 'slice', 'label', 'class_name'])
    if (df.groupby('subject').label.nunique() != 1).any():
        raise ValueError('A subject appears under more than one class label.')
    return df
