"""Image- and subject-level metrics, aggregation, calibration and subject-cluster bootstrap CIs.

Pure NumPy / scikit-learn: no TensorFlow import, so it runs anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)


def prob_cols(df):
    return sorted([c for c in df.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))


def classification_metrics(y, prob, class_names, present_only_macro=True) -> dict:
    """y: int labels; prob: (N,K). Macro metrics are over classes present in y (absent classes
    cannot have a defined recall); the per-class table still lists all K classes."""
    y = np.asarray(y, int)
    prob = np.asarray(prob, float)
    K = prob.shape[1]
    pred = prob.argmax(1)
    labels = sorted(set(y)) if present_only_macro else list(range(K))
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, labels=list(range(K)), average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "kappa": cohen_kappa_score(y, pred),
        "quadratic_kappa": cohen_kappa_score(y, pred, weights="quadratic"),
        "log_loss": float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-7, 1)).mean()),
        "brier": float(((prob - np.eye(K)[y]) ** 2).sum(1).mean()),
        "ece": expected_calibration_error(y, prob),
        "classes_in_macro": [class_names[i] for i in labels],
    }
    roc, pr = {}, {}
    for k in range(K):
        b = (y == k).astype(int)
        if 0 < b.sum() < len(b):
            roc[class_names[k]] = roc_auc_score(b, prob[:, k])
            pr[class_names[k]] = average_precision_score(b, prob[:, k])
    out["roc_auc"], out["pr_auc"] = roc, pr
    out["macro_roc_auc"] = float(np.mean(list(roc.values()))) if roc else None
    out["macro_pr_auc"] = float(np.mean(list(pr.values()))) if pr else None
    per = {}
    for k in range(K):
        tp = int(((pred == k) & (y == k)).sum())
        fn = int(((pred != k) & (y == k)).sum())
        fp = int(((pred == k) & (y != k)).sum())
        tn = int(((pred != k) & (y != k)).sum())
        per[class_names[k]] = {"support": tp + fn, "precision": tp / (tp + fp) if tp + fp else None,
                               "recall": tp / (tp + fn) if tp + fn else None,
                               "specificity": tn / (tn + fp) if tn + fp else None,
                               "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                               "fn": fn, "fp": fp}
    out["per_class"] = per
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=list(range(K))).tolist()
    # binary screening: any dementia vs none (class 0 = Non Demented)
    yb, pb = (y != 0).astype(int), (pred != 0).astype(int)
    tp, fn = int((yb & pb).sum()), int((yb & (1 - pb)).sum())
    tn, fp = int(((1 - yb) & (1 - pb)).sum()), int(((1 - yb) & pb).sum())
    out["screening"] = {"sensitivity": tp / (tp + fn) if tp + fn else None,
                        "specificity": tn / (tn + fp) if tn + fp else None,
                        "ppv": tp / (tp + fp) if tp + fp else None, "npv": tn / (tn + fn) if tn + fn else None,
                        "auc": roc_auc_score(yb, 1 - prob[:, 0]) if 0 < yb.sum() < len(yb) else None,
                        "tp": tp, "fn": fn, "tn": tn, "fp": fp}
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def expected_calibration_error(y, prob, n_bins=15):
    conf = prob.max(1)
    correct = prob.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def aggregate_subjects(df: pd.DataFrame, method="mean", label_col="label") -> pd.DataFrame:
    """One row per subject. method: 'mean' (average probabilities), 'logmean' (geometric mean),
    'vote' (majority of slice predictions; ties broken by mean probability)."""
    pc = prob_cols(df)
    K = len(pc)
    rows = []
    for sid, g in df.groupby("subject_id", sort=True):
        P = g[pc].to_numpy()
        if method == "mean":
            p = P.mean(0)
        elif method == "logmean":
            p = np.exp(np.log(np.clip(P, 1e-7, 1)).mean(0))
            p /= p.sum()
        elif method == "vote":
            votes = np.bincount(P.argmax(1), minlength=K).astype(float)
            p = votes / votes.sum() + 1e-6 * P.mean(0)  # tie-break
            p /= p.sum()
        else:
            raise ValueError(method)
        rows.append({"subject_id": sid, label_col: int(g[label_col].iloc[0]), "n_slices": len(g),
                     **{c: float(v) for c, v in zip(pc, p)}})
    return pd.DataFrame(rows)


def cm_metrics(cm: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, macro-F1 (classes present in the truth), MCC and very-mild
    (class 1) recall from a KxK confusion matrix (rows = truth). Matches scikit-learn."""
    cm = cm.astype(float)
    n = cm.sum()
    tp, t, p = np.diag(cm), cm.sum(1), cm.sum(0)
    present = t > 0
    recall = np.divide(tp, t, out=np.zeros_like(tp), where=t > 0)
    f1 = np.divide(2 * tp, t + p, out=np.zeros_like(tp), where=(t + p) > 0)
    c = tp.sum()
    den = np.sqrt((n ** 2 - (p ** 2).sum()) * (n ** 2 - (t ** 2).sum()))
    return {"accuracy": c / n, "balanced_accuracy": recall[present].mean(), "macro_f1": f1[present].mean(),
            "mcc": (c * n - (p * t).sum()) / den if den > 0 else 0.0,
            "very_mild_recall": recall[1] if t[1] > 0 else np.nan}


def cluster_bootstrap(subject_ids, y, prob, n_boot=2000, seed=0) -> dict:
    """95% percentile CIs resampling SUBJECTS with replacement, because slices of one subject are
    correlated and an image-level bootstrap would give falsely narrow intervals.
    Exact and fast: each subject contributes a fixed confusion matrix, so a resample's matrix is
    the count-weighted sum of its subjects' matrices. Works for image rows or one row per subject."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    K = prob.shape[1]
    uniq, inv = np.unique(np.asarray(subject_ids), return_inverse=True)
    M = np.zeros((len(uniq), K, K))
    np.add.at(M, (inv, y, np.asarray(prob).argmax(1)), 1)
    vals = {k: [] for k in cm_metrics(M.sum(0))}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        for k, v in cm_metrics(np.tensordot(w, M, 1)).items():
            if np.isfinite(v):
                vals[k].append(v)
    return {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None)
            for k, v in vals.items()}


def selective_curve(y, prob, thresholds=np.linspace(0.3, 0.99, 24)):
    """Accuracy / macro-F1 when predictions with max-probability < t are referred for review."""
    conf = prob.max(1)
    pred = prob.argmax(1)
    rows = []
    for t in thresholds:
        keep = conf >= t
        if keep.sum() == 0:
            break
        rows.append({"threshold": float(t), "coverage": float(keep.mean()),
                     "accuracy": float((pred[keep] == y[keep]).mean()),
                     "macro_f1": float(f1_score(y[keep], pred[keep], labels=sorted(set(y[keep])), average="macro",
                                                zero_division=0))})
    return pd.DataFrame(rows)
