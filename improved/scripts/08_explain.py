"""Explainability on held-out TEST subjects. usage: python 08_explain.py <run> [<run> ...]
Needs a saved checkpoint (config "save": true). Writes results/explain/<run>/{energy.csv, fig_*.png}.
Class predicted = argmax; target = predicted-class logit. No claim of clinical correctness is made."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2'); os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true'); os.environ.setdefault('CUDA_CACHE_MAXSIZE', '4294967296')
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from xdsnet.train import load_split, load_ckpt, CACHE, DEFAULT
from xdsnet.models import build
from xdsnet.data import Store
from xdsnet import explain as X, metrics as M
NAMES = ['Non Demented', 'Very mild', 'Mild', 'Moderate']
brain = np.load(CACHE / 'brain.npy', mmap_mode='r'); raw = np.load(CACHE / 'raw.npy', mmap_mode='r')

for run in sys.argv[1:]:
    cfg = {**DEFAULT, **json.loads((ROOT / 'results/runs' / run / 'config.json').read_text())}
    df, part = load_split(cfg); lab = df.label.to_numpy(); sub = df.subject.to_numpy()
    te = np.where(part == 'test')[0]
    model = build(cfg['backbone'], cfg['head'], cfg['attn']); load_ckpt(model, CACHE / 'ckpt' / f'{run}.npz')
    store = Store(cfg['input']); cm = X.cam_model(model); rng = np.random.default_rng(0)
    out = ROOT / 'results/explain' / run; out.mkdir(parents=True, exist_ok=True)
    # ---- quantitative: energy fractions on up to 40 slices per test subject (seeded)
    rows = []
    sample = np.concatenate([rng.choice(te[sub[te] == s], min(24, (sub[te] == s).sum()), replace=False) for s in np.unique(sub[te])])
    for i in range(0, len(sample), 32):
        b = sample[i:i + 32]; x = store.batch(b)[..., None]
        z = cm(x.astype('float32'), training=False)[1].numpy(); p = M.softmax(z); pred = p.argmax(1)
        c = X.grad_cam(cm, x, pred)
        for j, k in enumerate(b):
            mask = brain[k] > 0; head = raw[k] > 15
            f = X.energy_fractions(c[j], mask, head)
            rows.append(dict(idx=k, label=lab[k], pred=pred[j], correct=lab[k] == pred[j], in_brain=f[0], skull_scalp=f[1], background=f[2], border=X.border_fraction(c[j]), brain_area=mask.mean()))
    e = pd.DataFrame(rows); e.to_csv(out / 'energy.csv', index=False)
    print(run, '\n', e.groupby('label')[['in_brain', 'skull_scalp', 'background', 'border', 'brain_area']].mean().round(3), '\n', e.groupby('correct')[['in_brain', 'skull_scalp', 'border']].mean().round(3), flush=True)
    # ---- figure: correct and incorrect examples per class, three methods
    fig, ax = plt.subplots(8, 5, figsize=(11, 18)); r = 0
    for c in range(4):
        for ok in (True, False):
            cand = e[(e.label == c) & (e.correct == ok)]
            for a in ax[r]: a.axis('off')
            if len(cand):
                k = int(cand.sort_values('in_brain', ascending=False).idx.iloc[len(cand) // 2])    # median-ranked, not cherry-picked
                x = store.batch([k])[..., None].astype('float32'); z = model(x, training=False).numpy(); pr = M.softmax(z)[0]
                ax[r, 0].imshow(x[0, ..., 0], cmap='gray'); ax[r, 0].set_title(f"true {NAMES[c]}\npred {NAMES[pr.argmax()]} ({pr.max():.2f})", fontsize=8)
                maps = [('Grad-CAM', X.grad_cam(cm, x, np.array([pr.argmax()]))[0]), ('Grad-CAM++', X.grad_cam(cm, x, np.array([pr.argmax()]), pp=True)[0]),
                        ('Integrated grads', X.integrated_gradients(model, x, int(pr.argmax())))]
                for q, (n, m) in enumerate(maps, 1):
                    ax[r, q].imshow(x[0, ..., 0], cmap='gray'); ax[r, q].imshow(cv2.GaussianBlur(m, (0, 0), 2) if q == 3 else m, cmap='jet', alpha=.4); ax[r, q].set_title(n, fontsize=8)
                ax[r, 4].imshow(brain[k] > 0, cmap='gray'); ax[r, 4].set_title('approx. brain mask', fontsize=8)
            else:
                ax[r, 0].set_title(f'no {"correct" if ok else "incorrect"} {NAMES[c]} slice', fontsize=8)
            r += 1
    plt.tight_layout(); plt.savefig(out / 'fig_examples.png', dpi=150); plt.close()
    # ---- occlusion sensitivity on mean probability drop: 8x8 grid, 6 subjects per class (slices at middle position)
    occ = np.zeros((4, 8, 8)); n = np.zeros(4)
    for c in range(4):
        for s in np.unique(sub[te][lab[te] == c])[:6]:
            k = [i for i in te if sub[i] == s and df.slice[i] == 130][0] if any((sub[te] == s)) else None
            x = store.batch([k])[..., None].astype('float32'); base = M.softmax(model(x, training=False).numpy())[0, c]
            xs = np.repeat(x, 64, 0)
            for t in range(64): xs[t, t // 8 * 28:t // 8 * 28 + 28, t % 8 * 28:t % 8 * 28 + 28] = 0
            occ[c] += (base - M.softmax(model(xs, training=False).numpy())[:, c]).reshape(8, 8); n[c] += 1
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    for c in range(4): ax[c].imshow(occ[c] / max(n[c], 1), cmap='coolwarm', vmin=-.4, vmax=.4); ax[c].set_title(f'{NAMES[c]} (n={int(n[c])})', fontsize=8); ax[c].axis('off')
    plt.tight_layout(); plt.savefig(out / 'fig_occlusion.png', dpi=150); plt.close(); print('occlusion done', flush=True)
