"""Decode and resize all images once into a uint8 memmap on a LOCAL disk (not OneDrive).

    python scripts/build_cache.py --data-dir "C:/Users/Arnav Anand/OneDrive/Desktop/Disease Detection/Data" \
        --cache-dir D:/xdsnet_cache --resize stretch
    python scripts/build_cache.py ... --resize pad      # only needed for the FINAL_pad ablation

~4.3 GB per variant at 224x224 grey-scale. Set "cache_npy" in configs/base.json accordingly.
Originals are only read, never modified.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdsnet.pipeline import build_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--resize", default="stretch", choices=["stretch", "pad"])
ap.add_argument("--index", default=str(ROOT / "splits" / "file_index.csv"))
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
if "onedrive" in a.cache_dir.lower():
    print("WARNING: a cache inside OneDrive will be synced and slow; use a local folder.")
print("Wrote", build_cache(a.index, a.data_dir, a.cache_dir, resize=a.resize, workers=a.workers))
