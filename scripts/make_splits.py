"""Create subject-level split manifests.

Usage (on the machine that holds the images):
    python scripts/make_splits.py --data-dir "C:/.../Disease Detection/Data" --out splits

or, without the images, from a file list CSV with columns rel_path,file_name,class_name:
    python scripts/make_splits.py --file-list splits/file_index.csv --out splits

Outputs: file_index.csv, holdout_split.csv (image-level manifest), holdout_subjects.csv,
holdout_report.json, cv5_subjects.csv, cv5_report.json. All assertions must pass.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdsnet.data import (assert_no_leakage, attach_split, finalize_index, index_dataset, parse_name,  # noqa: E402
                         save_json, split_report, subject_kfold, subject_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--file-list")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.data_dir:
        index = index_dataset(a.data_dir)
    else:
        fl = pd.read_csv(a.file_list)
        parsed = pd.DataFrame([parse_name(n) for n in fl.file_name])
        index = finalize_index(pd.concat([fl[["rel_path", "file_name", "class_name"]].reset_index(drop=True), parsed], axis=1))
    index.to_csv(out / "file_index.csv", index=False)
    print(f"Indexed {len(index):,} images from {index.subject_id.nunique()} subjects")
    print(index.groupby("class_name").subject_id.nunique().to_string())

    subjects = subject_split(index, seed=a.seed)
    manifest = attach_split(index, subjects)
    assert_no_leakage(manifest)
    subjects.to_csv(out / "holdout_subjects.csv", index=False)
    manifest.to_csv(out / "holdout_split.csv", index=False)
    rep = split_report(manifest)
    rep["seed"] = a.seed
    rep["notes"] = ["Grouping unit = subject (OAS1_xxxx); MR1/MR2 sessions and all mpr runs stay together.",
                    "Moderate Dementia has only 2 subjects: 1 in train, 1 in test, none in validation."]
    save_json(rep, out / "holdout_report.json")
    print("Hold-out split OK (zero subject overlap).")
    print(pd.DataFrame(rep["subjects"]).T.to_string())

    cv = subject_kfold(index, n_folds=a.folds, seed=a.seed)
    cv_rep = {}
    for k, grp in cv.groupby("fold"):
        m = attach_split(index, grp[["subject_id", "split"]])
        assert_no_leakage(m)
        cv_rep[f"fold{k}"] = split_report(m)
    assert cv[cv.split == "test"].subject_id.value_counts().max() == 1, "a subject is tested twice"
    assert cv[cv.split == "test"].subject_id.nunique() == index.subject_id.nunique(), "a subject is never tested"
    cv.to_csv(out / f"cv{a.folds}_subjects.csv", index=False)
    save_json(cv_rep, out / f"cv{a.folds}_report.json")
    print(f"{a.folds}-fold subject CV OK: every subject tested exactly once, zero overlap in every fold.")


if __name__ == "__main__":
    main()
