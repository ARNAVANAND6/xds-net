"""Check that the dataset on disk matches the committed file index and subject split exactly.

    python scripts/verify_index.py --data-dir "C:/.../Disease Detection/Data"
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdsnet.data import index_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
a = ap.parse_args()
disk = index_dataset(a.data_dir)
ref = pd.read_csv(ROOT / "splits" / "file_index.csv")
missing, extra = set(ref.rel_path) - set(disk.rel_path), set(disk.rel_path) - set(ref.rel_path)
print(f"on disk {len(disk):,} | in index {len(ref):,} | missing {len(missing)} | extra {len(extra)}")
if missing or extra:
    print("examples missing:", sorted(missing)[:5], "extra:", sorted(extra)[:5])
    raise SystemExit("MISMATCH: regenerate the splits with scripts/make_splits.py --data-dir ...")
if not (disk.rel_path.tolist() == ref.rel_path.tolist()):
    raise SystemExit("Same files but different order: regenerate the index with make_splits.py --data-dir")
print("OK: the committed index and subject split apply to this dataset unchanged.")
