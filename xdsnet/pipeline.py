"""Image cache and tf.data input pipelines.

The 86,437 JPEGs are decoded and resized ONCE into a uint8 memory-mapped array on a
local (non-OneDrive) disk. Training then reads batches by index, which makes every
sampling strategy (natural, class-weighted, class-balanced) trivial and removes the
per-epoch JPEG decoding that dominated V4's 14-16 min epochs.

Pixel convention: the model receives RGB float32 in [0, 255]; each backbone's own
preprocessing lives inside the model (see models.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_cache(index_csv: str, data_dir: str, cache_dir: str, size=(224, 224), resize="stretch",
                workers: int = 8) -> Path:
    """Decode every image listed in index_csv (in that order) to a uint8 memmap [N, H, W]."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    index = pd.read_csv(index_csv)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{resize}_{size[0]}x{size[1]}"
    arr_path = cache_dir / f"images_{tag}.u8"
    meta_path = cache_dir / f"images_{tag}.json"
    mm = np.lib.format.open_memmap(str(arr_path) + ".npy", mode="w+", dtype=np.uint8,
                                   shape=(len(index), size[1], size[0]))
    channel_report = {"rgb_files_with_unequal_channels": 0}

    def load(i_rel):
        i, rel = i_rel
        with Image.open(Path(data_dir) / rel) as im:
            im.load()
            if im.mode not in ("L", "I;16"):
                rgb = np.asarray(im.convert("RGB"))
                if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
                    channel_report["rgb_files_with_unequal_channels"] += 1
            g = im.convert("L")
            if resize == "stretch":
                g = g.resize(size, Image.BILINEAR)
            elif resize == "pad":
                w, h = g.size
                s = min(size[0] / w, size[1] / h)
                g2 = g.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
                canvas = Image.new("L", size, 0)
                canvas.paste(g2, ((size[0] - g2.size[0]) // 2, (size[1] - g2.size[1]) // 2))
                g = canvas
            else:
                raise ValueError(resize)
            mm[i] = np.asarray(g, dtype=np.uint8)
        return i

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(load, enumerate(index.rel_path)), 1):
            if n % 10000 == 0 or n == len(index):
                print(f"cached {n:,}/{len(index):,}", flush=True)
    mm.flush()
    meta = {"n": len(index), "size": list(size), "resize": resize, "index_csv": str(index_csv),
            "rel_paths_sha": _sha(index.rel_path.tolist()), **channel_report}
    meta_path.write_text(json.dumps(meta, indent=2))
    if channel_report["rgb_files_with_unequal_channels"]:
        print("WARNING: some JPEGs are not grey-scale; the cache stores luminance only.")
    return Path(str(arr_path) + ".npy")


def _sha(items):
    import hashlib
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode())
        h.update(b"\n")
    return h.hexdigest()


class ImageStore:
    """Read-only access to the cache, aligned with the rows of file_index.csv."""

    def __init__(self, npy_path: str, expected_rel_paths=None):
        self.arr = np.load(npy_path, mmap_mode="r")
        meta = json.loads(Path(str(npy_path).replace(".u8.npy", ".json")).read_text())
        if expected_rel_paths is not None and meta["rel_paths_sha"] != _sha(list(expected_rel_paths)):
            raise ValueError("Cache does not match the file index (order or content changed). Rebuild it.")

    def batch(self, idx: np.ndarray) -> np.ndarray:
        order = np.argsort(idx)  # sorted reads are faster on a memmap
        out = np.empty((len(idx),) + self.arr.shape[1:], np.uint8)
        out[order] = self.arr[np.asarray(idx)[order]]
        return out


def make_dataset(store: ImageStore, rows: np.ndarray, labels: np.ndarray, n_classes: int, batch_size: int,
                 shuffle: bool = False, seed: int = 0, sample_weights: np.ndarray | None = None,
                 sampling_probs: np.ndarray | None = None, steps: int | None = None):
    """rows: positions in the cache. Yields (x[B,H,W,3] float32 0..255, one-hot y[, w]).

    sampling_probs: per-row probabilities for with-replacement sampling (balanced sampling);
    a fresh draw is made every epoch. Otherwise rows are shuffled (training) or kept in order.
    """
    import tensorflow as tf

    rows = np.asarray(rows, np.int64)
    labels = np.asarray(labels, np.int64)
    n = len(rows)
    rng = np.random.default_rng(seed)

    def epoch_order():
        if sampling_probs is not None:
            k = steps * batch_size if steps else n
            return rng.choice(n, size=k, replace=True, p=sampling_probs)
        return rng.permutation(n) if shuffle else np.arange(n)

    def gen():
        order = epoch_order()
        for s in range(0, len(order), batch_size):
            pos = order[s:s + batch_size]
            x = store.batch(rows[pos])
            y = np.eye(n_classes, dtype=np.float32)[labels[pos]]
            if sample_weights is not None:
                yield x, y, sample_weights[pos].astype(np.float32)
            else:
                yield x, y

    h, w = store.arr.shape[1:]
    sig = (tf.TensorSpec((None, h, w), tf.uint8), tf.TensorSpec((None, n_classes), tf.float32))
    if sample_weights is not None:
        sig = sig + (tf.TensorSpec((None,), tf.float32),)
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)

    def to_rgb(x, *rest):
        x = tf.cast(x, tf.float32)[..., None]
        return (tf.repeat(x, 3, axis=-1),) + tuple(rest)

    return ds.map(to_rgb, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def load_rgb(store: ImageStore, row: int) -> np.ndarray:
    g = np.asarray(store.arr[row], np.float32)
    return np.repeat(g[..., None], 3, axis=-1)
