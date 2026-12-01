# XDS-Net v7: subject-independent re-evaluation and improvement

This folder is a new project, kept separate from the V1–V6 notebooks. It does not modify
any original image, notebook or result. The original (image-level) V4 result is preserved
in `baseline_v4/` as a labelled baseline.

## Why v7 exists (audit summary)

* V4, the model in the IEEE draft, used a random **image-level** split. Its exact split has been
  reconstructed and verified: all 12,966 test files match `test_prediction_categorized.csv`.
  * **All 347 test subjects also appear in training** (median 170 training slices per test subject).
  * Each OASIS-1 session holds 3–4 repeated T1 acquisitions (`mpr-1..4`), each cut into 61 slices
    (100–160). **96.4%** of test slices have the *same slice of another acquisition of the same
    session* in training, and **99.6%** have that or an adjacent slice. The test set therefore
    measures recognition of near-duplicate images, not generalisation to new people.
* The dataset has **347 subjects**: 266 Non Demented, 58 Very mild, 21 Mild and **2 Moderate**.
  Any subject-independent result for Moderate Dementia rests on one test subject (hold-out) or
  two (cross-validation). Report it as such, or use the 3-class task (`"task": 3`, CDR 0 / 0.5 / ≥1).
* V5 crashed at the first training step: `enable_op_determinism()` has no deterministic GPU kernel
  for the sparse cross-entropy gradient in TF 2.10. v7 uses one-hot cross-entropy and leaves op
  determinism off by default (`deterministic_ops` in `configs/base.json`).
* V6 contains a correct subject-level splitter but was never run.

`baseline_v4/leakage_audit.json` holds these numbers. `baseline_v4/v4_image_level_split_reconstructed.csv`
is the exact V4 split.

## Layout

```
configs/base.json            shared settings (paths, training schedule, augmentation)
configs/experiments/*.json   one file per experiment (overrides base.json)
splits/                      subject-level splits (committed; regenerate only if the data change)
xdsnet/data.py               indexing, subject-ID parsing, stratified subject split, leakage asserts
xdsnet/pipeline.py           one-off uint8 image cache + tf.data pipelines (natural/weighted/balanced)
xdsnet/models.py             DenseNet121 / ResNet50 / EfficientNetB0 / MobileNetV2, SE, CBAM, heads
xdsnet/losses.py             CE, class weights, focal loss, balanced-sampling probabilities
xdsnet/metrics.py            all metrics, subject aggregation, calibration, subject-cluster bootstrap
xdsnet/explain.py            Grad-CAM, Grad-CAM++, occlusion, attribution-location analysis
scripts/make_splits.py       build split manifests (hold-out 70/15/15 + 5-fold subject CV)
scripts/verify_index.py      check the data on disk match the committed splits
scripts/build_cache.py       decode/resize once to a local memmap (~4.3 GB)
scripts/train.py             train + predict one experiment (selection on validation only)
scripts/evaluate.py          metrics.json per run (image + subject level, CIs, calibration)
scripts/select.py            choose each phase's winner from VALIDATION metrics only
scripts/explain.py           XAI figures and quantitative attribution summary for a run
scripts/make_tables.py       paper tables (CSV/LaTeX) and confusion matrices
scripts/frozen_feature_study.py  optional minutes-long screening of imbalance strategies
run_all.ps1                  the full programme in dependency order (restartable)
```

## Splits (already generated)

Grouping unit: subject `OAS1_xxxx` (MR1 and MR2 sessions and all acquisitions stay together).

| Split | Non Demented | Very mild | Mild | Moderate | Images |
|---|---:|---:|---:|---:|---:|
| train | 186 subj. | 40 | 15 | 1 | 60,695 |
| val   | 40 | 9 | 3 | 0 | 13,054 |
| test  | 40 | 9 | 3 | 1 | 12,688 |

`cv5_subjects.csv`: 5 stratified subject folds; every subject is tested exactly once, and each fold
holds out ~15% of its training subjects for validation. Assertions in `make_splits.py` verify zero
subject overlap in every partition.

## Running (Windows, existing `plant_disease_env`, TensorFlow 2.10)

No package upgrades are needed. `explain.py` uses OpenCV, which V4 already used.

```
conda activate plant_disease_env
cd <this folder>
python scripts/verify_index.py --data-dir "C:\Users\Arnav Anand\OneDrive\Desktop\Disease Detection\Data"
python scripts/build_cache.py  --data-dir "...\Data" --cache-dir D:\xdsnet_cache     # local disk, not OneDrive
#   then set "cache_npy" in configs/base.json if you used another folder
python scripts/train.py --exp configs/experiments/I0_ce.json --seed 1 --smoke --out results/smoke
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

The smoke run is the first time the TensorFlow code executes. The code was compiled, and every
non-TensorFlow part was tested on the real split, but TensorFlow was not available in the
environment where it was written. Report any error from the smoke run before starting long runs.

## Protocol rules built into the code

* Checkpoints, early stopping, LR schedule and stage choice use validation subjects only.
* `select.py` reads only validation metrics. A component is adopted only if it beats the simpler
  incumbent by more than max(0.005, SD across seeds).
* Test predictions are written once per run. Do not change a config after reading test results.
  If you must, say so in the paper and treat the test set as development data.
* CIs come from a subject-cluster bootstrap: slices of one person are not independent.
* Results are reported at slice level and at subject level (mean probability; majority vote).

## Compute

V4 took ~15 min per epoch, mostly JPEG decoding from OneDrive. The cache removes that cost.
Expect about 1.5–3 h per run on a mid-range GPU. `run_all.ps1` runs 41 trainings, about 80–110
GPU-hours. Ways to reduce this (record any you use in the paper):
* `"train_runs": "first"` trains on one acquisition per session (the others are near-repeats),
  so each epoch is ~4x faster;
* screen imbalance strategies with `frozen_feature_study.py`, then fully train only the top two;
* keep one seed for the phase-screening runs (the default) and three seeds for the final models.

## Not possible with the current data (state as limitations; do not simulate)

* **External validation (ADNI etc.)**: needs separately obtained data and a matching preprocessing pipeline.
* **Skull stripping**: the slices are raw `mpr` acquisitions saved as 2D JPEGs. Reliable skull
  stripping needs the 3D volumes (or OASIS's own masked images) and a tool such as SynthStrip
  or HD-BET. `explain.py` measures attribution falling outside the head and on its outer ring
  (a scalp/skull proxy), but that is not skull stripping.
* **Anatomical-region attribution**: no region labels exist for these slices.
* **Demographic subgroups**: need `oasis_cross-sectional.csv` (age, sex, MMSE, CDR) from the
  OASIS website. Add it and subgroup metrics can be computed from the saved predictions.
