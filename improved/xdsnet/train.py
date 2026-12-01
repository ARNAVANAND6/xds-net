"""Single-run trainer. One run = one config + one partition + one seed.

Outputs (results/runs/<run>/): config.json, history.csv, pred_val.npz, pred_test.npz, metrics.json
Checkpoints live in the cache directory (outside OneDrive)."""
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from . import metrics as M
from .data import Store, CACHE, epoch_indices, make_train, make_eval, augment
from .losses import make_loss
from .models import build, set_finetune
from .splitting import cv_partition, assert_disjoint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = dict(backbone='densenet121', head='orig', attn=None, loss='ce', sampling='natural', finetune=60,
               input='raw', flip='lr', epochs1=6, epochs2=8, images_per_epoch=12000, lr1=1e-3, lr2=1e-5,
               bs=32, patience=3, protocol='holdout', fold=0, seed=42)


def load_split(cfg):
    df = pd.read_csv(ROOT / 'splits/images.csv')
    subj = pd.read_csv(ROOT / 'splits/subjects.csv')
    if cfg['protocol'] == 'image':      # ORIGINAL, LEAKY image-level split: leakage quantification only
        from sklearn.model_selection import train_test_split
        tr, tmp = train_test_split(df.index, test_size=.30, random_state=42, stratify=df.label)
        va, te = train_test_split(tmp, test_size=.50, random_state=42, stratify=df.label[tmp])
        part = pd.Series('train', index=df.index)
        part[va], part[te] = 'val', 'test'
        return df, part.to_numpy()
    if cfg['protocol'] == 'holdout':
        part = df.holdout
    else:
        part = df.subject.map(dict(zip(subj.subject, cv_partition(subj, cfg['fold']))))
    assert_disjoint(df.subject, part)
    return df, part.to_numpy()


def save_ckpt(model, path):
    """Name-keyed weights: independent of the trainable flags, which reorder model.weights."""
    d = {v.name: v.numpy() for v in model.variables}
    assert len(d) == len(model.variables), 'duplicate variable names'
    np.savez(path, **{k.replace('/', '|'): a for k, a in d.items()})


def load_ckpt(model, path):
    z = np.load(path)
    for v in model.variables:
        v.assign(z[v.name.replace('/', '|')])


def predict(model, store, idx):
    f = tf.function(lambda x: model(tf.cast(x[..., None], tf.float32), training=False), reduce_retracing=True)
    return np.concatenate([tf.cast(f(b), tf.float32).numpy() for b in make_eval(store, idx)])


def subject_scores(df, idx, p):
    _, y, ps = M.aggregate(df.subject.to_numpy()[idx], df.label.to_numpy()[idx], p)
    return M.evaluate(y, ps)


def run(cfg, out_root=ROOT / 'results/runs', eval_test=True, save_weights=False):
    cfg = {**DEFAULT, **cfg}
    out = Path(out_root) / cfg['name']
    if (out / 'metrics.json').exists():
        print('skip (done)', cfg['name'], flush=True)
        return json.loads((out / 'metrics.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=1))
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    gen = tf.random.Generator.from_seed(cfg['seed'])
    df, part = load_split(cfg)
    lab, sub = df.label.to_numpy(), df.subject.to_numpy()
    tr, va, te = (np.where(part == p)[0] for p in ('train', 'val', 'test'))
    va_mon = va[df.slice.to_numpy()[va] % 3 == 0]     # checkpoint monitoring only; final metrics use all slices
    store = Store(cfg['input'])
    model = build(cfg['backbone'], cfg['head'], cfg['attn'])
    loss_fn = make_loss(cfg['loss'], lab[tr])
    ck = CACHE / 'ckpt' / f"{cfg['name']}.npz"
    ck.parent.mkdir(exist_ok=True)
    hist, best, t0 = [], -1., time.time()
    for stage, (epochs, lr) in enumerate([(cfg['epochs1'], cfg['lr1']), (cfg['epochs2'], cfg['lr2'])], 1):
        if stage == 2:
            if cfg['finetune'] == 0 or epochs == 0:
                break
            load_ckpt(model, ck)
        set_finetune(model, 0 if stage == 1 else cfg['finetune'])
        opt = tf.keras.optimizers.Adam(lr)
        tv = model.trainable_variables

        @tf.function
        def step(x, y):
            x = augment(tf.cast(x[..., None], tf.float32), gen, cfg['flip'])
            with tf.GradientTape() as t:
                z = tf.cast(model(x, training=True), tf.float32)
                loss = loss_fn(y, z)
                total = loss + (tf.add_n(model.losses) if model.losses else 0.)
            opt.apply_gradients(zip(t.gradient(total, tv), tv))
            return loss, tf.reduce_mean(tf.cast(tf.argmax(z, -1, tf.int32) == y, tf.float32))

        bad, since_lr = 0, 0
        for ep in range(epochs):
            t1 = time.time()
            idx = epoch_indices(tr, lab, sub, cfg['images_per_epoch'], cfg['sampling'], rng)
            r = np.array([[float(v) for v in step(x, y)] for x, y in make_train(store, idx, lab, cfg['bs'])])
            p = M.softmax(predict(model, store, va_mon))
            m, ms = M.evaluate(lab[va_mon], p), subject_scores(df, va_mon, p)
            score = m['macro_auc']                # threshold-free, comparable across losses
            hist.append(dict(stage=stage, epoch=ep + 1, lr=float(opt.learning_rate.numpy()), loss=r[:, 0].mean(),
                             acc=r[:, 1].mean(), val_acc=m['accuracy'], val_macro_f1=m['macro_f1'], val_macro_auc=score,
                             val_subj_macro_f1=ms['macro_f1'], val_subj_auc=ms['macro_auc'], sec=time.time() - t1))
            print(cfg['name'], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in hist[-1].items()}, flush=True)
            if score > best:
                best, bad, since_lr = score, 0, 0
                save_ckpt(model, ck)
            else:
                bad, since_lr = bad + 1, since_lr + 1
                if since_lr >= 2:
                    opt.learning_rate.assign(opt.learning_rate * .25)
                    since_lr = 0
                if bad >= cfg['patience']:
                    break
    load_ckpt(model, ck)
    pd.DataFrame(hist).to_csv(out / 'history.csv', index=False)
    res = dict(name=cfg['name'], train_sec=time.time() - t0, params=int(model.count_params()),
               trainable=int(sum(np.prod(v.shape) for v in model.trainable_variables)), ckpt=str(ck))
    for nm, idx in (('val', va),) + ((('test', te),) if eval_test else ()):
        t1 = time.time()
        z = predict(model, store, idx)
        res[f'{nm}_ms_per_image'] = 1000 * (time.time() - t1) / len(idx)
        p = M.softmax(z)
        np.savez_compressed(out / f'pred_{nm}.npz', idx=idx, logits=z.astype('float32'))
        res[f'{nm}_slice'], res[f'{nm}_subject'] = M.evaluate(lab[idx], p), subject_scores(df, idx, p)
    (out / 'metrics.json').write_text(json.dumps(res, indent=1, default=float))
    if not save_weights:
        os.remove(ck)
    return res
