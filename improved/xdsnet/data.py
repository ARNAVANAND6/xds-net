"""tf.data pipelines over the uint8 memmap cache. Validation/test are never resampled."""
import os
from pathlib import Path
import numpy as np
import tensorflow as tf

CACHE = Path(os.environ.get('XDSNET_CACHE', Path(os.environ.get('LOCALAPPDATA', '.')) / 'xdsnet_cache'))


class Store:
    def __init__(self, kind='raw'):
        self.x = np.load(CACHE / f'{kind}.npy', mmap_mode='r')

    def batch(self, idx):
        return np.stack([self.x[i] for i in idx])


def epoch_indices(rows, labels, subjects, n, sampling, rng):
    """n training rows for one epoch.
    natural : uniform over images (natural class prevalence)
    balanced: class-uniform, then subject-uniform within class (removes scan-count bias)"""
    if sampling == 'natural':
        return rng.choice(rows, min(n, len(rows)), replace=False)
    by = {}
    for r in rows:
        by.setdefault(labels[r], {}).setdefault(subjects[r], []).append(r)
    cls, out = sorted(by), []
    for c in rng.choice(cls, n):
        s = list(by[c])
        out.append(rng.choice(by[c][s[rng.integers(len(s))]]))
    return np.array(out)


def make_train(store, idx, labels, bs):
    def gen():
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            yield store.batch(b), labels[b].astype('int32')
    return tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec((bs, 224, 224), tf.uint8), tf.TensorSpec((bs,), tf.int32))).prefetch(4)


def make_eval(store, idx, bs=64):
    def gen():
        for i in range(0, len(idx), bs):
            yield store.batch(idx[i:i + bs])
    return tf.data.Dataset.from_generator(gen, output_signature=tf.TensorSpec((None, 224, 224), tf.uint8)).prefetch(4)


def augment(x, rng, flip_axis='lr'):
    """x: float (B,224,224,1), 0-255; rng: tf.random.Generator.

    Slices are stored with the anterior-posterior axis horizontal, so the anatomically
    valid left-right mirror is a VERTICAL image flip. flip_axis='ap' reproduces the
    original manuscript's horizontal (anterior-posterior) flip."""
    b = tf.shape(x)[0]

    def u(lo, hi):
        return rng.uniform((b,), lo, hi)
    f = tf.where(u(0., 1.) < .5, -1., 1.)
    one = tf.ones_like(f)
    fx, fy = (f, one) if flip_axis == 'ap' else (one, f)
    a, z, c = u(-.03, .03) * 2 * np.pi, u(.94, 1.06), 111.5
    a0, a1 = tf.cos(a) * z * fx, -tf.sin(a) * z * fy
    b0, b1 = tf.sin(a) * z * fx, tf.cos(a) * z * fy
    t = tf.stack([a0, a1, c - a0 * c - a1 * c, b0, b1, c - b0 * c - b1 * c, tf.zeros(b), tf.zeros(b)], 1)
    x = tf.raw_ops.ImageProjectiveTransformV3(images=x, transforms=t, output_shape=[224, 224], fill_value=0.,
                                              interpolation='BILINEAR', fill_mode='CONSTANT')
    m = tf.reduce_mean(x, [1, 2, 3], keepdims=True)
    return tf.clip_by_value((x - m) * u(.92, 1.08)[:, None, None, None] + m, 0., 255.)
