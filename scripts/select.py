"""Choose the configuration for the next phase using VALIDATION metrics only.

    python scripts/select.py --phase imbalance
    python scripts/select.py --phase architecture
    python scripts/select.py --phase finetune

A candidate replaces the simpler incumbent only if its mean validation score (over the seeds
that were run) beats the incumbent by more than max(0.005, SD_incumbent, SD_candidate).
This implements "only introduce components that demonstrate measurable improvements".
Test metrics are never read by this script.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHASES = {
    # phase: (incumbent, candidates, config keys carried forward)
    "imbalance": ("I0_ce", ["I1_weighted_ce", "I2_sqrt_weighted_ce", "I3_focal", "I4_balanced_sampling"],
                  ["loss", "focal_gamma", "focal_alpha", "imbalance", "class_weight_power", "class_weight_cap",
                   "sampling_power"]),
    "architecture": ("@imbalance", ["A1_light_head", "A2_gapgmp_head", "A3_se", "A4_cbam"], ["head", "attention"]),
    "finetune": ("@architecture", ["F0_frozen", "F2_last120", "F3_last250"], ["fine_tune", "fine_tune_last_n"]),
}
SCORE = ("val", "image", "macro_f1")  # primary validation criterion
TIEBREAK = ("val", "subject_mean", "macro_f1")


def scores(exp):
    vals = []
    for m in (ROOT / "results" / "runs" / exp / "holdout").glob("seed*/metrics.json"):
        r = json.loads(m.read_text())
        assert SCORE[0] == "val"
        vals.append((r[SCORE[0]][SCORE[1]][SCORE[2]], r[TIEBREAK[0]][TIEBREAK[1]][TIEBREAK[2]]))
    return np.array(vals)


def run_config(exp):
    m = sorted((ROOT / "results" / "runs" / exp / "holdout").glob("seed*/run_info.json"))
    if not m:
        raise FileNotFoundError(f"No finished runs for {exp}")
    return json.loads(m[0].read_text())["config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=list(PHASES))
    a = ap.parse_args()
    inc, cands, keys = PHASES[a.phase]
    if inc.startswith("@"):
        inc = json.loads((ROOT / "results" / "selected" / f"{inc[1:]}.json").read_text())["chosen_experiment"]
    table = {}
    for e in [inc] + cands:
        s = scores(e)
        if len(s):
            table[e] = {"n_seeds": int(len(s)), "val_macro_f1_mean": float(s[:, 0].mean()),
                        "val_macro_f1_sd": float(s[:, 0].std(ddof=1)) if len(s) > 1 else 0.0,
                        "val_subject_macro_f1_mean": float(s[:, 1].mean())}
    if inc not in table:
        raise SystemExit(f"Incumbent {inc} has no finished runs")
    best = inc
    for e in cands:
        if e not in table:
            print("not run yet:", e)
            continue
        margin = max(0.005, table[best]["val_macro_f1_sd"], table[e]["val_macro_f1_sd"])
        if table[e]["val_macro_f1_mean"] > table[best]["val_macro_f1_mean"] + margin:
            best = e
    cfg = run_config(best)
    out = {"phase": a.phase, "criterion": "mean validation image-level macro-F1 (present classes)",
           "chosen_experiment": best, "config_overrides": {k: cfg.get(k) for k in keys}, "table": table}
    p = ROOT / "results" / "selected" / f"{a.phase}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
