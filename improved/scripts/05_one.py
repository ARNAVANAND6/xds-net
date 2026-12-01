import os, sys, json, time, ctypes; from pathlib import Path
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true'); os.environ.setdefault('CUDA_CACHE_MAXSIZE', '4294967296'); os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


class MS(ctypes.Structure):
    _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'ave')]


def free_commit_gb():
    s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return s.apf / 2**30


# Guard: never download pretrained weights implicitly (needs the user's approval first). Exits before any TensorFlow import.
WEIGHTS = {'densenet121': 'densenet121_weights_tf_dim_ordering_tf_kernels_notop.h5', 'resnet50': 'resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5',
           'efficientnetb0': 'efficientnetb0_notop.h5', 'mobilenetv2': 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5'}
_w = Path.home() / '.keras/models' / WEIGHTS[json.loads(sys.argv[1]).get('backbone', 'densenet121')]
if not _w.exists(): print(f'SKIPPED: pretrained weights not on disk ({_w.name}); download not approved', flush=True); sys.exit(3)


while True:                           # wait for 11 GB free commit: GPU allocations on WDDM count against it
    if free_commit_gb() >= 11: break
    print(f'waiting for memory: {free_commit_gb():.1f} GB free commit', flush=True); time.sleep(60)
from xdsnet.train import run
c = json.loads(sys.argv[1]); run(c, save_weights=c.get('save', False))
