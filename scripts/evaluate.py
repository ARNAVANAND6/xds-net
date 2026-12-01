"""Compute all metrics for finished runs (no TensorFlow needed).

    python scripts/evaluate.py                       # every run under results/runs
    python scripts/evaluate.py --run results/runs/E0_v4_subject/holdout/seed42

Writes metrics.json next to each run's predictions, with image-level and subject-level
(mean-probability and majority-vote) results for val and test, subject-cluster bootstrap
95% CIs, calibration, screening metrics and a selective-prediction (referral) curve.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdsnet.metrics import (aggregate_subjects, classification_metrics,  # noqa: E402
                            cluster_bootstrap, prob_cols, selective_curve)


def evaluate_run(run: Path, n_boot=2000, force=False):
    target = run / "metrics.json"
    if target.exists() and not force:
        return json.loads(target.read_text())
    info = json.loads((run / "run_info.json").read_text())
    names = info["class_names"]
    res = {"experiment": info["experiment"], "seed": info["seed"], "split": info["split"]}
    for part in ("val", "test"):
        df = pd.read_csv(run / f"{part}_predictions.csv")
        pc = prob_cols(df)
        y, P = df.label.to_numpy(), df[pc].to_numpy()
        r = {"image": classification_metrics(y, P, names)}
        if part == "test":
            r["image"]["ci95"] = cluster_bootstrap(df.subject_id.to_numpy(), y, P, n_boot)
        for method in ("mean", "vote"):
            s = aggregate_subjects(df, method)
            ys, Ps = s.label.to_numpy(), s[pc].to_numpy()
            r[f"subject_{method}"] = classification_metrics(ys, Ps, names)
            if part == "test":
                r[f"subject_{method}"]["ci95"] = cluster_bootstrap(s.subject_id.to_numpy(), ys, Ps, n_boot)
                s.to_csv(run / f"test_subject_predictions_{method}.csv", index=False)
        r["selective_image"] = selective_curve(y, P).to_dict("records")
        res[part] = r
    res["cost"] = {k: info.get(k) for k in ("params_stage2", "params_stage1", "flops_per_image", "checkpoint_mb",
                                           "infer_ms_per_image_batch32", "infer_ms_single", "stage1_s", "stage2_s",
                                           "fine_tuned_layers", "selected_stage")}
    target.write_text(json.dumps(res, indent=2, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runs = [Path(a.run)] if a.run else sorted(p.parent for p in (ROOT / "results" / "runs").rglob("test_predictions.csv"))
    for run in runs:
        r = evaluate_run(run, a.n_boot, a.force)
        t = r["test"]
        print(f"{run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}: test image macroF1 {t['image']['macro_f1']:.4f} "
              f"| subject(mean) macroF1 {t['subject_mean']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
