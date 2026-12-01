"""Train and predict ONE experiment on a subject-level split.

    python scripts/train.py --exp configs/experiments/E0_v4_subject.json --seed 42
    python scripts/train.py --exp configs/experiments/E0_v4_subject.json --seed 42 --split cv5 --fold 2

Model selection (checkpoint, early stopping, LR schedule, stage choice) uses the VALIDATION
subjects only. Test probabilities are written once, after selection, for scripts/evaluate.py.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_config(exp_path):
    base = json.loads((ROOT / "configs" / "base.json").read_text())
    exp = json.loads(Path(exp_path).read_text())
    cfg = {**base, **{k: v for k, v in exp.items() if k != "augmentation"}}
    cfg["augmentation"] = {**base.get("augmentation", {}), **exp.get("augmentation", {})}
    # experiments may inherit choices made earlier on validation data (see scripts/select.py)
    for src in cfg.pop("inherit", []):
        path = ROOT / src
        if not path.exists():
            raise FileNotFoundError(f"{src} not found: run scripts/select.py for the earlier phase first")
        cfg.update(json.loads(path.read_text())["config_overrides"])
        cfg.update({k: v for k, v in exp.items() if k not in ("inherit", "augmentation")})  # exp keys win
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="holdout", help="holdout | cv5")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline end to end")
    a = ap.parse_args()

    cfg = load_config(a.exp)
    exp_name = Path(a.exp).stem
    split_tag = "holdout" if a.split == "holdout" else f"{a.split}_fold{a.fold}"
    out = Path(a.out or ROOT / "results" / "runs" / exp_name / split_tag / f"seed{a.seed}")
    if (out / "test_predictions.csv").exists() and not a.smoke:
        print("Already finished:", out)
        return
    out.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    from xdsnet.data import CLASS_NAMES, THREE_CLASS_NAMES
    from xdsnet.losses import class_weights, make_loss, sampling_probabilities
    from xdsnet.metrics import aggregate_subjects, classification_metrics
    from xdsnet.models import build_model, count_params, flops_per_image, set_finetune
    from xdsnet.pipeline import ImageStore, make_dataset

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    tf.keras.utils.set_random_seed(a.seed)
    if cfg.get("deterministic_ops"):
        # NB: in TF 2.10 this crashes sparse CE gradients on GPU (seen in V5); we use one-hot CE.
        tf.config.experimental.enable_op_determinism()

    # ------------------------------------------------------------------ data
    index = pd.read_csv(ROOT / cfg["file_index"])
    if a.split == "holdout":
        subj = pd.read_csv(ROOT / cfg["holdout_subjects"])[["subject_id", "split"]]
    else:
        cv = pd.read_csv(ROOT / cfg["cv_subjects"])
        subj = cv[cv.fold == a.fold][["subject_id", "split"]]
    index = index.merge(subj, on="subject_id", how="left", validate="m:1")
    assert index.split.notna().all()
    assert index.groupby("subject_id").split.nunique().max() == 1, "subject leakage"
    task = int(cfg.get("task", 4))
    class_names = CLASS_NAMES if task == 4 else THREE_CLASS_NAMES
    K = len(class_names)
    index["label"] = index[f"label{task}"]
    index["row"] = np.arange(len(index))

    store = ImageStore(cfg["cache_npy"].format(resize=cfg.get("resize", "stretch")), index.rel_path)
    tr = index[index.split == "train"]
    if cfg.get("train_runs", "all") == "first":  # optional: one acquisition run per session
        first = tr.groupby(["subject_id", "session"]).run.transform("min")
        tr = tr[tr.run == first]
    va, te = index[index.split == "val"], index[index.split == "test"]
    if a.smoke:
        tr = tr.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 64), random_state=0))
        va = va.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 32), random_state=0))
        te = te.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 32), random_state=0))
    ytr = tr.label.to_numpy()
    bs = int(cfg["batch_size"])

    strategy = cfg.get("imbalance", "none")
    sw, probs, steps = None, None, None
    if strategy == "class_weight":
        w = class_weights(ytr, K, power=cfg.get("class_weight_power", 1.0), cap=cfg.get("class_weight_cap"))
        sw = w[ytr]
        cfg["_class_weights"] = w.tolist()
    elif strategy == "balanced_sampling":
        probs = sampling_probabilities(ytr, K, power=cfg.get("sampling_power", 1.0))
        steps = int(np.ceil(len(tr) / bs))
    elif strategy != "none":
        raise ValueError(strategy)
    train_ds = make_dataset(store, tr.row.to_numpy(), ytr, K, bs, shuffle=True, seed=a.seed,
                            sample_weights=sw, sampling_probs=probs, steps=steps)

    def predict(model, frame):
        ds = make_dataset(store, frame.row.to_numpy(), frame.label.to_numpy(), K, bs * 2)
        return model.predict(ds.map(lambda x, y: x), verbose=0)

    # ------------------------------------------------------------------ model
    model, feat, clf, backbone = build_model(cfg, K, seed=a.seed)
    loss = make_loss(cfg, K)
    monitor, mode = cfg.get("monitor", "val_macro_f1"), cfg.get("monitor_mode", "max")

    class ValMetrics(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p = predict(self.model, va)
            m = classification_metrics(va.label.to_numpy(), p, class_names)
            s = aggregate_subjects(va.assign(**{f"p{k}": p[:, k] for k in range(K)}), "mean")
            ms = classification_metrics(s.label.to_numpy(), s[[f"p{k}" for k in range(K)]].to_numpy(), class_names)
            logs.update({"val_macro_f1": m["macro_f1"], "val_bal_acc": m["balanced_accuracy"],
                         "val_ce": m["log_loss"], "val_acc": m["accuracy"], "val_mcc": m["mcc"],
                         "val_subject_macro_f1": ms["macro_f1"], "val_subject_bal_acc": ms["balanced_accuracy"],
                         "lr": float(tf.keras.backend.get_value(self.model.optimizer.lr))})
            print(f" - val macroF1 {m['macro_f1']:.4f} balAcc {m['balanced_accuracy']:.4f} CE {m['log_loss']:.4f}"
                  f" | subject macroF1 {ms['macro_f1']:.4f}", flush=True)

    def callbacks(stage):
        return [ValMetrics(),
                tf.keras.callbacks.ModelCheckpoint(str(out / f"{stage}.ckpt"), monitor=monitor, mode=mode,
                                                   save_best_only=True, save_weights_only=True, verbose=1),
                tf.keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=cfg["early_stop_patience"],
                                                 restore_best_weights=False),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_ce", mode="min", factor=cfg["lr_factor"],
                                                     patience=cfg["lr_patience"], min_lr=1e-7, verbose=1),
                tf.keras.callbacks.CSVLogger(str(out / f"{stage}_epochs.csv")),
                tf.keras.callbacks.TerminateOnNaN()]

    e1, e2 = (1, 1) if a.smoke else (cfg["epochs_stage1"], cfg["epochs_stage2"])
    timings, best = {}, {}
    model.compile(tf.keras.optimizers.Adam(cfg["lr_stage1"]), loss=loss)
    params_stage1 = count_params(model)
    t0 = time.time()
    h1 = model.fit(train_ds, epochs=e1, callbacks=callbacks("stage1"), verbose=2)
    timings["stage1_s"] = time.time() - t0
    best["stage1"] = (max if mode == "max" else min)(h1.history[monitor])
    model.load_weights(str(out / "stage1.ckpt"))

    n_ft = 0
    if cfg.get("fine_tune", True):
        n_ft = set_finetune(backbone, cfg)
        model.compile(tf.keras.optimizers.Adam(cfg["lr_stage2"]), loss=loss)
        params_stage2 = count_params(model)
        t0 = time.time()
        h2 = model.fit(train_ds, epochs=e2, callbacks=callbacks("stage2"), verbose=2)
        timings["stage2_s"] = time.time() - t0
        best["stage2"] = (max if mode == "max" else min)(h2.history[monitor])
    else:
        params_stage2 = None
    chosen = (max if mode == "max" else min)(best, key=best.get)
    model.load_weights(str(out / f"{chosen}.ckpt"))
    model.save_weights(str(out / "selected.ckpt"))

    # ------------------------------------------------------------------ predictions
    cols = ["rel_path", "subject_id", "session", "run", "slice", "class_name", "label"]
    for name, frame in [("val", va), ("test", te)]:
        p = predict(model, frame)
        df = frame[cols].copy()
        for k in range(K):
            df[f"p{k}"] = p[:, k]
        df.to_csv(out / f"{name}_predictions.csv", index=False)

    # ------------------------------------------------------------------ cost
    x = tf.zeros([32, *cfg["img_size"], 3])
    model.predict(x, verbose=0)
    t0 = time.time()
    for _ in range(10):
        model.predict(x, verbose=0)
    batch_ms = (time.time() - t0) / 320 * 1000
    one = tf.zeros([1, *cfg["img_size"], 3])
    fn = tf.function(lambda t: model(t, training=False))
    fn(one)
    t0 = time.time()
    for _ in range(50):
        fn(one).numpy()
    single_ms = (time.time() - t0) / 50 * 1000
    ckpt_mb = sum(f.stat().st_size for f in out.glob("selected.ckpt*")) / 2**20

    info = {"experiment": exp_name, "seed": a.seed, "split": split_tag, "task": task, "class_names": class_names,
            "config": cfg, "selected_stage": chosen, "best_val_monitor": best, "monitor": monitor,
            "fine_tuned_layers": n_ft, "params_stage1": params_stage1, "params_stage2": params_stage2,
            "flops_per_image": flops_per_image(model, tuple(cfg["img_size"])),
            "checkpoint_mb": ckpt_mb, "infer_ms_per_image_batch32": batch_ms, "infer_ms_single": single_ms,
            "train_images": int(len(tr)), "val_images": int(len(va)), "test_images": int(len(te)),
            "train_subjects": int(tr.subject_id.nunique()), "val_subjects": int(va.subject_id.nunique()),
            "test_subjects": int(te.subject_id.nunique()), **timings, "smoke": a.smoke,
            "tensorflow": tf.__version__, "python": sys.version, "platform": platform.platform(),
            "gpus": [d.name for d in tf.config.list_physical_devices("GPU")]}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=float))
    for stage in ("stage1", "stage2"):  # keep only the selected weights
        for f in out.glob(f"{stage}.ckpt*"):
            f.unlink()
    print("Finished:", out)


if __name__ == "__main__":
    main()
