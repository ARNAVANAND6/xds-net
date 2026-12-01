"""Explainability for one trained run, on SUBJECT-INDEPENDENT test images.

    python scripts/explain.py --run results/runs/FINAL/holdout/seed42 --per-cell 25

For each class x {correct, incorrect}, samples up to --per-cell test slices (at most 3 per
subject, so a single subject cannot dominate), computes Grad-CAM, Grad-CAM++ and (for the
figure examples) occlusion maps, and writes:
  xai_locations.csv   attribution-mass fractions (inner head / outer ring / background / border)
  xai_summary.csv     the same, averaged per class x correctness x method
  xai_grid.png        one correct and one incorrect example per class with all three maps
Interpretation: maps show sensitivity of the model's output, not clinical reasoning.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--per-cell", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = Path(a.run)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from xdsnet.explain import attribution_location, gradcam, gradcam_pp, occlusion, upsample
    from xdsnet.models import build_model
    from xdsnet.pipeline import ImageStore, load_rgb

    info = json.loads((run / "run_info.json").read_text())
    cfg, names = info["config"], info["class_names"]
    model, feat, clf, _ = build_model({**cfg, "pretrained": None}, len(names))
    model.load_weights(str(run / "selected.ckpt")).expect_partial()

    index = pd.read_csv(ROOT / cfg["file_index"])
    store = ImageStore(cfg["cache_npy"].format(resize=cfg.get("resize", "stretch")), index.rel_path)
    row_of = dict(zip(index.rel_path, range(len(index))))
    te = pd.read_csv(run / "test_predictions.csv")
    pc = [f"p{k}" for k in range(len(names))]
    te["pred"] = te[pc].to_numpy().argmax(1)
    te["correct"] = te.pred == te.label
    rng = np.random.default_rng(a.seed)

    picks = []
    for (lab, ok), g in te.groupby(["label", "correct"]):
        g = g.groupby("subject_id", group_keys=False).apply(lambda s: s.sample(min(3, len(s)), random_state=a.seed))
        picks.append(g.sample(min(a.per_cell, len(g)), random_state=a.seed))
    picks = pd.concat(picks)

    rows = []
    for r in picks.itertuples():
        x = load_rgb(store, row_of[r.rel_path])
        for meth, fn in (("gradcam", gradcam), ("gradcam++", gradcam_pp)):
            cam, p, k = fn(feat, clf, x)
            loc = attribution_location(upsample(cam, x.shape[:2]), x[..., 0])
            rows.append({"rel_path": r.rel_path, "subject_id": r.subject_id, "label": names[r.label],
                         "pred": names[k], "correct": bool(r.correct), "method": meth, "p_pred": float(p[k]), **loc})
    loc = pd.DataFrame(rows)
    loc.to_csv(run / "xai_locations.csv", index=False)
    summ = loc.groupby(["label", "correct", "method"])[[c for c in loc if c.startswith(("frac_", "area_"))]].mean()
    summ["n"] = loc.groupby(["label", "correct", "method"]).size()
    summ.to_csv(run / "xai_summary.csv")
    print(summ.round(3).to_string())

    # figure: per class, one correct and (if any) one incorrect example
    ex = picks.groupby(["label", "correct"], group_keys=False).head(1).sort_values(["label", "correct"], ascending=[True, False])
    fig, axes = plt.subplots(len(ex), 4, figsize=(12, 3 * len(ex)))
    axes = np.atleast_2d(axes)
    for ax_row, r in zip(axes, ex.itertuples()):
        x = load_rgb(store, row_of[r.rel_path])
        g1, p, k = gradcam(feat, clf, x)
        g2, _, _ = gradcam_pp(feat, clf, x)
        oc, _ = occlusion(model, x, k)
        panels = [("input", None), ("Grad-CAM", upsample(g1, x.shape[:2])),
                  ("Grad-CAM++", upsample(g2, x.shape[:2])), ("Occlusion", oc)]
        for ax, (title, m) in zip(ax_row, panels):
            ax.imshow(x[..., 0], cmap="gray")
            if m is not None:
                ax.imshow(m, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        ax_row[0].set_ylabel(f"{names[r.label]}")
        ax_row[0].set_title(f"true {names[r.label]}\npred {names[k]} ({p[k]:.2f})", fontsize=8,
                            color="green" if r.correct else "red")
    fig.tight_layout()
    fig.savefig(run / "xai_grid.png", dpi=180)
    print("Wrote", run / "xai_grid.png")


if __name__ == "__main__":
    main()
