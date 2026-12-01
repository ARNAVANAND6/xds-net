"""Collect metrics.json files into paper-ready tables (CSV + LaTeX) and figures.

    python scripts/make_tables.py

Outputs in results/tables/:
  holdout_summary.csv / .tex   mean ± SD over seeds, test set, image and subject level
  cv_summary.csv / .tex        5-fold subject CV: pooled out-of-fold metrics and per-fold mean ± SD
  per_class_<exp>.csv          per-class recall/precision for each experiment (mean over seeds)
  confusion_<exp>.png          image- and subject-level confusion matrices (first seed)
The original image-level V4 result is added as a clearly labelled baseline row.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdsnet.metrics import aggregate_subjects, classification_metrics, prob_cols  # noqa: E402

TAB = ROOT / "results" / "tables"
COLS = [("image", "accuracy"), ("image", "balanced_accuracy"), ("image", "macro_f1"), ("image", "weighted_f1"),
        ("image", "mcc"), ("image", "macro_roc_auc"), ("image", "macro_pr_auc"), ("image", "ece"),
        ("subject_mean", "accuracy"), ("subject_mean", "balanced_accuracy"), ("subject_mean", "macro_f1"),
        ("subject_mean", "mcc"), ("subject_vote", "macro_f1")]


def vm_recall(m):
    return m["per_class"]["Very mild Dementia"]["recall"] if "Very mild Dementia" in m["per_class"] else None


def collect():
    rows = []
    for f in (ROOT / "results" / "runs").rglob("metrics.json"):
        r = json.loads(f.read_text())
        row = {"experiment": r["experiment"], "split": r["split"], "seed": r["seed"],
               "val_macro_f1": r["val"]["image"]["macro_f1"]}
        for lvl, k in COLS:
            row[f"{lvl}.{k}"] = r["test"][lvl][k]
        row["image.very_mild_recall"] = vm_recall(r["test"]["image"])
        row["subject_mean.very_mild_recall"] = vm_recall(r["test"]["subject_mean"])
        row["image.screen_sens"] = r["test"]["image"]["screening"]["sensitivity"]
        row["image.screen_spec"] = r["test"]["image"]["screening"]["specificity"]
        for k, v in r["cost"].items():
            if k == "params_stage2" and v:
                row["params_total"], row["params_trainable_ft"] = v["total"], v["trainable"]
            elif k == "params_stage1" and v:
                row["params_trainable_head"] = v["trainable"]
                row.setdefault("params_total", v["total"])
            elif not isinstance(v, dict):
                row[k] = v
        row["train_h"] = ((r["cost"].get("stage1_s") or 0) + (r["cost"].get("stage2_s") or 0)) / 3600
        row["_dir"] = str(f.parent)
        rows.append(row)
    return pd.DataFrame(rows)


def mean_sd(df, keys):
    num = df.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    g = num.groupby([df[k] for k in keys])
    m, s, n = g.mean(), g.std(ddof=1), g.size()
    out = m.copy()
    for c in m.columns:
        out[c] = [f"{a:.4f} ± {b:.4f}" if np.isfinite(b) else f"{a:.4f}" for a, b in zip(m[c], s[c])]
    out.insert(0, "n_runs", n)
    return out.reset_index()


def baseline_row():
    b = json.loads((ROOT / "baseline_v4" / "v4_reported_results.json").read_text())
    return {"experiment": "V4 (paper, IMAGE-LEVEL split - leaky, not comparable)", "split": "image-level",
            "n_runs": 1, "image.accuracy": b["accuracy"], "image.balanced_accuracy": b["balanced_accuracy"],
            "image.macro_f1": b["macro_f1"], "image.weighted_f1": b["weighted_f1"], "image.mcc": b["mcc"],
            "image.macro_roc_auc": b["macro_roc_auc"], "image.very_mild_recall": b["very_mild_recall"]}


def pooled_cv(df):
    rows = []
    cv = df[df.split.str.startswith("cv")]
    for (exp, seed), g in cv.groupby(["experiment", "seed"]):
        preds = pd.concat([pd.read_csv(Path(d) / "test_predictions.csv") for d in g._dir], ignore_index=True)
        info = json.loads((Path(g._dir.iloc[0]) / "run_info.json").read_text())
        names = info["class_names"]
        P = preds[prob_cols(preds)].to_numpy()
        mi = classification_metrics(preds.label.to_numpy(), P, names)
        s = aggregate_subjects(preds, "mean")
        ms = classification_metrics(s.label.to_numpy(), s[prob_cols(s)].to_numpy(), names)
        rows.append({"experiment": exp, "seed": seed, "folds": len(g), "subjects": int(s.shape[0]),
                     "pooled.image.macro_f1": mi["macro_f1"], "pooled.image.balanced_accuracy": mi["balanced_accuracy"],
                     "pooled.image.mcc": mi["mcc"], "pooled.image.very_mild_recall": vm_recall(mi),
                     "pooled.subject.macro_f1": ms["macro_f1"], "pooled.subject.balanced_accuracy": ms["balanced_accuracy"],
                     "pooled.subject.mcc": ms["mcc"], "pooled.subject.very_mild_recall": vm_recall(ms),
                     "pooled.subject.confusion": ms["confusion_matrix"]})
    return pd.DataFrame(rows)


def confusion_figs(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for exp, g in df[df.split == "holdout"].groupby("experiment"):
        r = json.loads((Path(sorted(g._dir)[0]) / "metrics.json").read_text())
        names = list(r["test"]["image"]["per_class"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, lvl, title in [(axes[0], "image", "Slices"), (axes[1], "subject_mean", "Subjects (mean prob.)")]:
            cm = np.array(r["test"][lvl]["confusion_matrix"])
            rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{cm[i, j]}\n{100 * rown[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if rown[i, j] > 0.6 else "black")
            short = [n.replace(" Dementia", "").replace("Non Demented", "Non") for n in names]
            ax.set_xticks(range(len(names)), short, rotation=30)
            ax.set_yticks(range(len(names)), short)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(title)
        fig.suptitle(f"{exp} - subject-independent test set")
        fig.tight_layout()
        fig.savefig(TAB / f"confusion_{exp}.png", dpi=200)
        plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    df = collect()
    if df.empty:
        raise SystemExit("No metrics.json found: run scripts/evaluate.py first")
    df.drop(columns=["_dir"]).to_csv(TAB / "all_runs.csv", index=False)
    hold = mean_sd(df[df.split == "holdout"].drop(columns=["_dir"]), ["experiment"])
    hold = pd.concat([pd.DataFrame([baseline_row()]), hold], ignore_index=True)
    hold.to_csv(TAB / "holdout_summary.csv", index=False)
    keep = ["experiment", "n_runs", "image.balanced_accuracy", "image.macro_f1", "image.mcc",
            "image.very_mild_recall", "subject_mean.balanced_accuracy", "subject_mean.macro_f1", "subject_mean.mcc"]
    hold[[c for c in keep if c in hold]].to_latex(TAB / "holdout_summary.tex", index=False, na_rep="--")
    cv = pooled_cv(df)
    if not cv.empty:
        cv.to_csv(TAB / "cv_summary.csv", index=False)
        cv.drop(columns=["pooled.subject.confusion"]).to_latex(TAB / "cv_summary.tex", index=False, float_format="%.4f")
    confusion_figs(df)
    print(hold[[c for c in keep if c in hold]].to_string(index=False))


if __name__ == "__main__":
    main()
