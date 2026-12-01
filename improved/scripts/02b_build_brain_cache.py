"""Skull-stripped cache from raw.npy (see xdsnet/brainmask.py)."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from xdsnet.brainmask import brain_mask
import os
CACHE = Path(os.environ['LOCALAPPDATA']) / 'xdsnet_cache'

def job(rows):
    r = np.load(CACHE / 'raw.npy', mmap_mode='r')
    v = np.stack([r[i] for i in rows]); m = brain_mask(v)
    return rows, v * m, m.mean((1, 2))

if __name__ == '__main__':
    df = pd.read_csv(ROOT / 'splits/images.csv'); n = len(df)
    out = np.lib.format.open_memmap(CACHE / 'brain.npy', 'w+', np.uint8, (n, 224, 224)); frac = np.zeros(n, np.float32)
    jobs = [g.sort_values('slice').index.to_numpy() for _, g in df.groupby(['subject', 'session', 'mpr'])]
    with ProcessPoolExecutor(3) as ex:
        for s in range(0, len(jobs), 48):
            for rows, b, f in ex.map(job, jobs[s:s + 48]): out[rows] = b; frac[rows] = f
            out.flush(); print(s, len(jobs), flush=True)
    np.save(CACHE / 'brain_frac.npy', frac); print('done')
