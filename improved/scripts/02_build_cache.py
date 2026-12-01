"""Decode all JPEGs once (OpenCV, area-resized to 224x224 gray uint8) into raw.npy, outside OneDrive."""
import sys, os; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
CACHE = Path(os.environ['LOCALAPPDATA']) / 'xdsnet_cache'; CACHE.mkdir(exist_ok=True)
DATA = ROOT.parent / 'Data'; S = 224

def scan_job(args):
    rows, paths = args
    raw = np.stack([cv2.resize(cv2.imread(str(DATA / p), 0), (S, S), interpolation=cv2.INTER_AREA) for p in paths])
    return rows, raw

if __name__ == '__main__':
    df = pd.read_csv(ROOT / 'splits/images.csv'); n = len(df)
    raw = np.lib.format.open_memmap(CACHE / 'raw.npy', 'w+', np.uint8, (n, S, S))
    jobs = []
    for _, g in df.groupby(['subject', 'session', 'mpr']):
        g = g.sort_values('slice'); jobs.append((g.index.to_numpy(), g.path.tolist()))
    with ProcessPoolExecutor(3) as ex:
        for s in range(0, len(jobs), 48):   # bounded batches keep result queue (and RAM) small
            for rows, r in ex.map(scan_job, jobs[s:s + 48]):
                raw[rows] = r
            raw.flush(); print(s, len(jobs), flush=True)
    print('done')
