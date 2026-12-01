"""Dataset indexing, subject-ID parsing and subject-level splitting for OASIS-1 slices.

File names follow  OAS1_<subject>_<session>_mpr-<run>_<slice>.jpg , e.g.
OAS1_0181_MR1_mpr-2_145.jpg. In OASIS-1 each session contains 3-4 repeated
T1-weighted acquisitions (mpr-1..mpr-4) of the same person, and MR2 is a repeat
session of the same person a few days later. All of these belong to ONE subject,
so the grouping unit for splitting is the subject ID  OAS1_<subject>.

No original image is moved, copied or modified by this module.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Canonical class order used in every output of this project (ordered by severity).
CLASS_NAMES = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
CDR = {"Non Demented": 0.0, "Very mild Dementia": 0.5, "Mild Dementia": 1.0, "Moderate Dementia": 2.0}
# Optional 3-class task: CDR 0 / 0.5 / >=1 (Mild and Moderate merged).
THREE_CLASS = {"Non Demented": 0, "Very mild Dementia": 1, "Mild Dementia": 2, "Moderate Dementia": 2}
THREE_CLASS_NAMES = ["Non Demented", "Very mild Dementia", "Mild-or-Moderate Dementia"]

NAME_RE = re.compile(r"^(OAS1_\d{4})_(MR\d)_mpr-(\d+)_(\d+)\.(?:jpe?g|png)$", re.I)


def parse_name(file_name: str) -> dict:
    m = NAME_RE.match(Path(file_name).name)
    if not m:
        raise ValueError(f"Cannot parse subject ID from file name: {file_name}")
    return {"subject_id": m.group(1).upper(), "session": m.group(2).upper(),
            "run": int(m.group(3)), "slice": int(m.group(4))}


def index_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Index <data_dir>/<class folder>/*.jpg. Raises on unknown folders or unparsable names."""
    data_dir = Path(data_dir)
    rows = []
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        if folder.name not in CLASS_NAMES:
            raise ValueError(f"Unexpected class folder: {folder}")
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            rows.append({"rel_path": f"{folder.name}/{path.name}", "file_name": path.name,
                         "class_name": folder.name, **parse_name(path.name)})
    if not rows:
        raise ValueError(f"No images found under {data_dir}")
    return finalize_index(pd.DataFrame(rows))


def finalize_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label4"] = df.class_name.map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(int)
    df["label3"] = df.class_name.map(THREE_CLASS).astype(int)
    df["cdr"] = df.class_name.map(CDR)
    # Every subject must carry exactly one label (OASIS-1 CDR is per subject).
    n_labels = df.groupby("subject_id").class_name.nunique()
    bad = n_labels[n_labels > 1]
    if len(bad):
        raise ValueError(f"Subjects with more than one class label: {bad.index.tolist()[:10]}")
    if df.rel_path.duplicated().any():
        raise ValueError("Duplicate file paths in index")
    return df.sort_values(["label4", "rel_path"]).reset_index(drop=True)


def _alloc(n: int, frac_val: float, frac_test: float) -> tuple[int, int]:
    """Number of (val, test) subjects for a class with n subjects.
    1 subject  -> train only; 2 subjects -> 1 train + 1 test (no val);
    >=3        -> at least one in val and test."""
    if n <= 1:
        return 0, 0
    if n == 2:
        return 0, 1
    n_test = max(1, int(round(n * frac_test)))
    n_val = max(1, int(round(n * frac_val)))
    if n_test + n_val >= n:
        raise ValueError(f"Not enough subjects ({n}) for a train/val/test split")
    return n_val, n_test


def subject_split(index: pd.DataFrame, seed: int = 42, frac_val: float = 0.15,
                  frac_test: float = 0.15) -> pd.DataFrame:
    """Stratified (by class) subject-level hold-out split. Returns subject -> split table."""
    subjects = index.groupby("subject_id").agg(class_name=("class_name", "first"),
                                               label4=("label4", "first"), n_images=("rel_path", "size"))
    rng = np.random.default_rng(seed)
    assign = {}
    for label, grp in subjects.groupby("label4", sort=True):
        ids = sorted(grp.index)
        rng.shuffle(ids)
        n_val, n_test = _alloc(len(ids), frac_val, frac_test)
        for i, sid in enumerate(ids):
            assign[sid] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    subjects["split"] = subjects.index.map(assign)
    return subjects.reset_index()


def subject_kfold(index: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Stratified subject-level K-fold. Each subject is the test subject in exactly one fold.
    Within each outer fold, ~15% of the remaining subjects per class are held out for validation
    (model selection), so test subjects are never used for selection."""
    subjects = index.groupby("subject_id").agg(class_name=("class_name", "first"),
                                               label4=("label4", "first"), n_images=("rel_path", "size"))
    rng = np.random.default_rng(seed)
    fold_of = {}
    for _, grp in subjects.groupby("label4", sort=True):
        ids = sorted(grp.index)
        rng.shuffle(ids)
        offset = int(rng.integers(n_folds))  # rotate so small classes do not always land in fold 0
        for i, sid in enumerate(ids):
            fold_of[sid] = (i + offset) % n_folds
    subjects["test_fold"] = subjects.index.map(fold_of)
    rows = []
    for k in range(n_folds):
        rest = subjects[subjects.test_fold != k]
        val_ids = set()
        for _, grp in rest.groupby("label4"):
            ids = sorted(grp.index)
            rng.shuffle(ids)
            n_val = int(round(len(ids) * 0.15)) if len(ids) >= 3 else 0
            val_ids.update(ids[:n_val])
        for sid, row in subjects.iterrows():
            split = "test" if row.test_fold == k else ("val" if sid in val_ids else "train")
            rows.append({"fold": k, "subject_id": sid, "class_name": row.class_name, "split": split})
    return pd.DataFrame(rows)


def attach_split(index: pd.DataFrame, subject_table: pd.DataFrame) -> pd.DataFrame:
    out = index.merge(subject_table[["subject_id", "split"]], on="subject_id", how="left", validate="m:1")
    if out.split.isna().any():
        raise AssertionError("Some images have no split assignment")
    return out


def assert_no_leakage(manifest: pd.DataFrame) -> None:
    """Hard checks: no subject (hence no session, run or slice) in more than one partition."""
    per_subject = manifest.groupby("subject_id").split.nunique()
    leaked = per_subject[per_subject > 1]
    assert leaked.empty, f"Subject leakage: {leaked.index.tolist()[:10]}"
    sets = {s: set(manifest.loc[manifest.split == s, "subject_id"]) for s in ("train", "val", "test")}
    assert not sets["train"] & sets["val"], "train/val subject overlap"
    assert not sets["train"] & sets["test"], "train/test subject overlap"
    assert not sets["val"] & sets["test"], "val/test subject overlap"
    assert manifest.rel_path.is_unique, "duplicate image rows"
    for s in ("train", "val", "test"):
        assert sets[s], f"empty {s} split"


def split_report(manifest: pd.DataFrame) -> dict:
    img = manifest.groupby(["split", "class_name"]).size().unstack(fill_value=0)
    sub = manifest.groupby(["split", "class_name"]).subject_id.nunique().unstack(fill_value=0)
    cols = [c for c in CLASS_NAMES if c in img.columns]
    img, sub = img[cols], sub[cols]
    return {
        "images": {s: {c: int(v) for c, v in r.items()} for s, r in img.iterrows()},
        "subjects": {s: {c: int(v) for c, v in r.items()} for s, r in sub.iterrows()},
        "image_fraction": {s: round(float(img.loc[s].sum() / img.values.sum()), 4) for s in img.index},
        "subject_fraction": {s: round(float(sub.loc[s].sum() / sub.values.sum()), 4) for s in sub.index},
    }


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
