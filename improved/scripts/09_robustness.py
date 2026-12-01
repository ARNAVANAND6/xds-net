"""Subject-level robustness of a saved model on TEST subjects under image perturbations (3-class, every 4th slice).
usage: python 09_robustness.py <run>"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2'); os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true'); os.environ.setdefault('CUDA_CACHE_MAXSIZE', '4294967296')
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd
from xdsnet.train import load_split, load_ckpt, CACHE, DEFAULT
from xdsnet.models import build
from xdsnet.data import Store
from xdsnet import metrics as M
run = sys.argv[1]
cfg = {**DEFAULT, **json.loads((ROOT / 'results/runs' / run / 'config.json').read_text())}
df, part = load_split(cfg); te = np.where((part == 'test') & (df.slice.to_numpy() % 4 == 0))[0]
sub, lab = df.subject.to_numpy(), df.label.to_numpy()
model = build(cfg['backbone'], cfg['head'], cfg['attn']); load_ckpt(model, CACHE / 'ckpt' / f'{run}.npz')
x = Store(cfg['input']).batch(te).astype('float32'); rng = np.random.default_rng(0)
P = {'clean': lambda a: a, 'noise_s5': lambda a: a + rng.normal(0, 5, a.shape), 'noise_s15': lambda a: a + rng.normal(0, 15, a.shape),
     'blur_s1': lambda a: np.stack([cv2.GaussianBlur(i, (0, 0), 1) for i in a]), 'blur_s2': lambda a: np.stack([cv2.GaussianBlur(i, (0, 0), 2) for i in a]),
     'contrast_0.8': lambda a: a * .8, 'contrast_1.2': lambda a: a * 1.2, 'bias_field': lambda a: a * (1 + .25 * np.linspace(-1, 1, 224))[None, None, :],
     'rotate_10deg': lambda a: np.stack([cv2.warpAffine(i, cv2.getRotationMatrix2D((112, 112), 10, 1), (224, 224)) for i in a])}
rows = []
for n, f in P.items():
    xp = np.clip(f(x), 0, 255).astype('float32')[..., None]; z = np.concatenate([model(xp[i:i + 64], training=False).numpy() for i in range(0, len(xp), 64)])
    _, y, p = M.aggregate(sub[te], lab[te], M.softmax(z)); m = M.evaluate(np.minimum(y, 2), M.merge3(p))
    rows.append(dict(perturbation=n, **{k: round(m[k], 4) for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'mcc', 'macro_auc')}))
d = pd.DataFrame(rows); d.to_csv(ROOT / 'results' / f'robustness_{run}.csv', index=False); print(d.to_string())
