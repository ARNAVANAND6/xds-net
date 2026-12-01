"""Grad-CAM, Grad-CAM++, occlusion sensitivity and a quantitative check of WHERE attribution falls.

All maps are for the class LOGIT (pre-softmax), which avoids the saturation problem of the
softmax-based Grad-CAM used in V4 (gradients vanish when p -> 1).

Attribution location is summarised with a head mask computed from the image itself
(Otsu threshold + largest component + hole filling). The outer ring of the head mask is a
rough PROXY for scalp/skull; it is not a segmentation. Without skull-stripped images or
anatomical labels these numbers say where attribution falls, not whether it is clinically
meaningful.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def _maps(feature_extractor, classifier, x, class_index=None):
    x = tf.convert_to_tensor(x[None] if x.ndim == 3 else x, tf.float32)
    A = feature_extractor(x, training=False)
    with tf.GradientTape(persistent=True) as t:
        t.watch(A)
        logits = classifier(A, training=False)
        k = int(tf.argmax(logits[0])) if class_index is None else int(class_index)
        score = logits[:, k]
    g = t.gradient(score, A)
    return A[0].numpy(), g[0].numpy(), tf.nn.softmax(logits[0]).numpy(), k


def _norm(m):
    m = np.maximum(m, 0)
    return m / m.max() if m.max() > 0 else m


def gradcam(feature_extractor, classifier, x, class_index=None):
    A, g, p, k = _maps(feature_extractor, classifier, x, class_index)
    w = g.mean(axis=(0, 1))
    return _norm((A * w).sum(-1)), p, k


def gradcam_pp(feature_extractor, classifier, x, class_index=None):
    """Grad-CAM++ (Chattopadhay et al., WACV 2018), closed-form with first-order gradients."""
    A, g, p, k = _maps(feature_extractor, classifier, x, class_index)
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + A.sum(axis=(0, 1), keepdims=True) * g3
    alpha = np.where(denom != 0, g2 / np.where(denom != 0, denom, 1), 0)
    w = (alpha * np.maximum(g, 0)).sum(axis=(0, 1))
    return _norm((A * w).sum(-1)), p, k


def occlusion(model, x, class_index, patch=28, stride=14, fill=0.0, batch=64):
    """Drop in the class probability when a patch is replaced by `fill` (0 = background black)."""
    h, w = x.shape[:2]
    base = float(model(x[None], training=False)[0, class_index])
    coords = [(i, j) for i in range(0, h - patch + 1, stride) for j in range(0, w - patch + 1, stride)]
    heat = np.zeros((h, w))
    cnt = np.zeros((h, w))
    for s in range(0, len(coords), batch):
        chunk = coords[s:s + batch]
        xs = np.repeat(x[None], len(chunk), 0)
        for n, (i, j) in enumerate(chunk):
            xs[n, i:i + patch, j:j + patch] = fill
        p = model(xs, training=False).numpy()[:, class_index]
        for (i, j), pi in zip(chunk, p):
            heat[i:i + patch, j:j + patch] += base - pi
            cnt[i:i + patch, j:j + patch] += 1
    return _norm(heat / np.maximum(cnt, 1)), base


def head_mask(gray: np.ndarray, ring_px: int = 10):
    """gray: HxW uint8/float. Returns (head, inner, ring) boolean masks."""
    import cv2
    g = np.clip(gray, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        head = th > 0
    else:
        head = lab == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    head = head.astype(np.uint8) * 255
    flood = head.copy()
    cv2.floodFill(flood, np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8), (0, 0), 255)
    head = (head | cv2.bitwise_not(flood)) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    inner = cv2.erode(head.astype(np.uint8), k) > 0
    return head, inner, head & ~inner


def attribution_location(cam_up: np.ndarray, gray: np.ndarray, ring_px=10, border_frac=0.06) -> dict:
    """Fractions of total (non-negative) attribution mass in each region; cam_up is HxW."""
    head, inner, ring = head_mask(gray, ring_px)
    h, w = cam_up.shape
    b = max(1, int(round(border_frac * min(h, w))))
    border = np.zeros_like(head)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    m = np.maximum(cam_up, 0)
    tot = m.sum() + 1e-12
    return {"frac_inner_head": float(m[inner].sum() / tot), "frac_outer_ring": float(m[ring].sum() / tot),
            "frac_background": float(m[~head].sum() / tot), "frac_image_border": float(m[border].sum() / tot),
            "area_inner_head": float(inner.mean()), "area_outer_ring": float(ring.mean()),
            "area_background": float((~head).mean()), "peak_in_background": bool(~head.flat[int(np.argmax(m))])}


def upsample(cam, size):
    return tf.image.resize(cam[..., None], size, method="bilinear").numpy()[..., 0]
