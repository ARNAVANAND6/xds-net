"""Losses and class-imbalance strategies. All weights are computed from the TRAINING split only."""
from __future__ import annotations

import numpy as np


def class_weights(train_labels, n_classes, power=1.0, cap=None):
    """w_k = (N / (K N_k))^power, renormalised so the mean weight over training images is 1.
    power=1: fully balanced; power=0.5: square-root (tempered). Classes absent from training -> 0."""
    counts = np.bincount(train_labels, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    present = counts > 0
    w[present] = (counts.sum() / (present.sum() * counts[present])) ** power
    w /= (w[train_labels]).mean()
    if cap is not None:
        w = np.minimum(w, cap)
    return w


def sampling_probabilities(train_labels, n_classes, power=1.0):
    """Per-image draw probabilities so that class k is drawn with probability ∝ N_k^(1-power).
    power=1 -> every class equally often; power=0.5 -> ∝ sqrt(N_k); power=0 -> natural."""
    counts = np.bincount(train_labels, minlength=n_classes).astype(float)
    cls_p = np.where(counts > 0, counts ** (1 - power), 0)
    cls_p /= cls_p.sum()
    p = cls_p[train_labels] / counts[train_labels]
    return p / p.sum()


def make_loss(cfg, n_classes):
    import tensorflow as tf
    kind = cfg.get("loss", "ce")
    ls = cfg.get("label_smoothing", 0.0)
    if kind in ("ce", "weighted_ce"):
        # weighting (if any) enters through per-sample weights supplied by the dataset
        return tf.keras.losses.CategoricalCrossentropy(label_smoothing=ls)
    if kind == "focal":
        gamma = float(cfg.get("focal_gamma", 2.0))
        alpha = cfg.get("focal_alpha")  # None or list of K floats
        alpha_t = tf.constant(alpha if alpha is not None else [1.0] * n_classes, tf.float32)

        def focal(y_true, y_pred):
            p = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
            ce = -y_true * tf.math.log(p)
            return tf.reduce_sum(alpha_t * tf.pow(1.0 - p, gamma) * ce, axis=-1)
        focal.__name__ = "focal_loss"
        return focal
    raise ValueError(kind)
