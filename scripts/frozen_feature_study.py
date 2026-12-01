"""OPTIONAL fast screening: frozen ImageNet DenseNet121 features + head only, no augmentation.

    python scripts/frozen_feature_study.py extract      # ~once, writes results/frozen/features.npy
    python scripts/frozen_feature_study.py screen --seeds 42 43 44

Compares CE / weighted CE / sqrt-weighted CE / focal / balanced sampling on the hold-out split
with the v4 head trained on cached 1024-d GAP features (minutes instead of hours).
Use it to shortlist; report the FULL two-stage runs (scripts/train.py) in the paper.
Selection uses validation only; test numbers are written but must not drive choices.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "frozen"

VARIANTS = {
    "ce": {},
    "weighted_ce": {"imbalance": "class_weight", "class_weight_power": 1.0, "class_weight_cap": 8.0},
    "sqrt_weighted_ce": {"imbalance": "class_weight", "class_weight_power": 0.5},
    "focal_g2": {"loss": "focal", "focal_gamma": 2.0},
    "balanced_sampling_sqrt": {"imbalance": "balanced_sampling", "sampling_power": 0.5},
}


def extract(cfg):
    import tensorflow as tf
    from xdsnet.pipeline import ImageStore, make_dataset
    index = pd.read_csv(ROOT / cfg["file_index"])
    store = ImageStore(cfg["cache_npy"].format(resize=cfg["resize"]), index.rel_path)
    base = tf.keras.applications.DenseNet121(include_top=False, weights="imagenet", input_shape=(224, 224, 3),
                                             pooling="avg")
    inp = tf.keras.Input((224, 224, 3))
    m = tf.keras.Model(inp, base(tf.keras.applications.densenet.preprocess_input(inp), training=False))
    ds = make_dataset(store, np.arange(len(index)), np.zeros(len(index), int), 4, 128).map(lambda x, y: x)
    F = m.predict(ds, verbose=1).astype(np.float16)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "features.npy", F)


def screen(cfg, seeds):
    import tensorflow as tf
    from xdsnet.losses import class_weights, make_loss, sampling_probabilities
    from xdsnet.metrics import aggregate_subjects, classification_metrics
    from xdsnet.data import CLASS_NAMES
    F = np.load(OUT / "features.npy").astype(np.float32)
    index = pd.read_csv(ROOT / cfg["file_index"]).merge(
        pd.read_csv(ROOT / cfg["holdout_subjects"])[["subject_id", "split"]], on="subject_id")
    y = index.label4.to_numpy()
    sp = {s: np.flatnonzero(index.split == s) for s in ("train", "val", "test")}
    K = 4
    rows = []
    for name, v in VARIANTS.items():
        c = {**cfg, **v}
        for seed in seeds:
            tf.keras.utils.set_random_seed(seed)
            L = tf.keras.layers
            m = tf.keras.Sequential([tf.keras.Input((1024,)), L.BatchNormalization(), L.Dropout(0.3),
                                     L.Dense(512, activation="relu"), L.BatchNormalization(), L.Dropout(0.45),
                                     L.Dense(K, activation="softmax")])
            m.compile(tf.keras.optimizers.Adam(1e-3), loss=make_loss(c, K))
            tr = sp["train"]
            ytr = y[tr]
            sw = None
            if c.get("imbalance") == "class_weight":
                sw = class_weights(ytr, K, c["class_weight_power"], c.get("class_weight_cap"))[ytr]
            if c.get("imbalance") == "balanced_sampling":
                p = sampling_probabilities(ytr, K, c["sampling_power"])
                tr = np.random.default_rng(seed).choice(tr, size=len(tr) * 12, p=p)
                ytr = y[tr]
                epochs = 1
            else:
                epochs = 12
            best, best_w = -1, None
            for _ in range(epochs if epochs > 1 else 1):
                m.fit(F[tr], np.eye(K)[ytr], sample_weight=sw, batch_size=256, epochs=1, verbose=0, shuffle=True)
                pv = m.predict(F[sp["val"]], verbose=0, batch_size=2048)
                f1 = classification_metrics(y[sp["val"]], pv, CLASS_NAMES)["macro_f1"]
                if f1 > best:
                    best, best_w = f1, m.get_weights()
            m.set_weights(best_w)
            for part in ("val", "test"):
                P = m.predict(F[sp[part]], verbose=0, batch_size=2048)
                mi = classification_metrics(y[sp[part]], P, CLASS_NAMES)
                df = index.iloc[sp[part]][["subject_id"]].assign(label=y[sp[part]], **{f"p{k}": P[:, k] for k in range(K)})
                s = aggregate_subjects(df)
                ms = classification_metrics(s.label.to_numpy(), s[[f"p{k}" for k in range(K)]].to_numpy(), CLASS_NAMES)
                rows.append({"variant": name, "seed": seed, "part": part, "macro_f1": mi["macro_f1"],
                             "balanced_accuracy": mi["balanced_accuracy"], "mcc": mi["mcc"],
                             "very_mild_recall": mi["per_class"]["Very mild Dementia"]["recall"],
                             "moderate_recall": mi["per_class"]["Moderate Dementia"]["recall"],
                             "fn_very_mild_as_non": mi["confusion_matrix"][1][0],
                             "subject_macro_f1": ms["macro_f1"], "subject_bal_acc": ms["balanced_accuracy"]})
            print(name, seed, "val macroF1 %.4f" % best, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "screen_runs.csv", index=False)
    summ = df.groupby(["part", "variant"]).agg(["mean", "std"]).drop(columns="seed")
    summ.to_csv(OUT / "screen_summary.csv")
    print(summ.loc["val"].round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "screen"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "base.json").read_text())
    extract(cfg) if a.cmd == "extract" else screen(cfg, a.seeds)
