# XDS-Net: Explainable Dementia Staging from Brain MRI

XDS-Net (eXplainable Dense Staging Network) classifies brain MRI slices into four dementia stages: **Non Demented, Very Mild, Mild and Moderate Dementia**. It uses an ImageNet-pretrained **DenseNet121** backbone with a custom classification head, and **Grad-CAM** to show which image regions drive each prediction.

> Research paper: *XDS-Net: An Explainable DenseNet121-Based Network for Multi-Stage Dementia Classification from Brain MRI*
> Arnav Anand, Dr. Chetana Hooda, Dr. Atul Tripathi — University School of Automation and Robotics, GGSIPU, Delhi. IEEE-format manuscript, 2026.

**Research and education only. This is not a clinical diagnostic system.**

## Model

- Backbone: DenseNet121 (ImageNet weights), about 7.57 million parameters in total.
- Head: global average pooling, batch normalisation, dropout and a 512-unit dense layer.
- Training in two stages: the head is trained with the backbone frozen, then the deepest 60 DenseNet121 layers are fine-tuned.
- Data: 86,437 OASIS-1 MRI slices, natural class imbalance kept (no resampling).
- Explainability: Grad-CAM heatmaps (Grad-CAM++ and occlusion in v7).

## Results reported in the paper (V4, image-level split)

Held-out test set of 12,966 slices, random image-level 70/15/15 split:

| Metric | Value |
|---|---:|
| Accuracy | 96.98% |
| Macro F1 | 0.9566 |
| Matthews correlation coefficient | 0.9164 |
| Macro ROC-AUC | 0.9978 |
| Dementia vs no-dementia sensitivity / specificity | 88.62% / 99.54% |

Very mild dementia is the weakest class (85.4% recall).

### Known limitation: subject leakage

An audit of the V4 split (`baseline_v4/leakage_audit.json`) found that all 347 test subjects also appear in training, and 99.6% of test slices have the same or an adjacent slice of the same session in training. The figures above therefore measure slice-level performance, not generalisation to unseen patients. **v7 exists to fix this.**

## v7: subject-independent re-evaluation

- Subject-level splits (`OAS1_xxxx` kept together): hold-out 70/15/15 and stratified 5-fold cross-validation, with leakage assertions.
- 19 experiment configurations: backbones (DenseNet121, ResNet50, EfficientNetB0, MobileNetV2), SE and CBAM attention, head variants, fine-tuning depth, and imbalance strategies (weighted CE, focal loss, balanced sampling).
- Model selection on validation subjects only; subject-cluster bootstrap confidence intervals; slice- and subject-level metrics; calibration.

Full protocol, layout and run instructions: [docs/V7_PROTOCOL.md](docs/V7_PROTOCOL.md).

## Subject-level experiments in progress (`improved/`)

`improved/` holds the subject-independent experiment programme that is currently running: 53 test, 52 validation and 242 training subjects, with ablations on loss (cross-entropy, weighted, focal, balanced sampling), attention (SE, CBAM), head size and fine-tuning depth. Per-run configs, training histories, metrics and predictions are in `improved/results/runs/`, and every change and incident is logged in [improved/docs/EXPERIMENT_LOG.md](improved/docs/EXPERIMENT_LOG.md).

Early runs show that performance on unseen patients is far lower than the image-level figures, especially for the Very mild and Mild classes. The final configuration has not been selected yet, so these numbers are not final results.

## Repository layout

```
notebooks/       development history: v1, actual model, v4 (paper model), v5 (two datasets, ~98k images), v6 (subject split)
models/          trained Keras models: final DenseNet121 (V4, paper) and an earlier baseline CNN
baseline_v4/     reconstructed V4 split, test predictions, reported results and leakage audit
xdsnet/          v7 core library: data, pipeline, models, losses, metrics, explainability
scripts/         v7 index check, cache, splits, train, evaluate, select, explain, tables
configs/         v7 base settings and one JSON per experiment
splits/          v7 subject-level split manifests
tests/           unit tests for the non-TensorFlow parts
run_all.ps1      v7 experiment programme in dependency order
improved/        subject-level experiment programme being run, with per-run results and experiment log
```

The trained model in `models/final_densenet121_dementia_model.keras` is the V4 paper model (image-level split). Load it with `tf.keras.models.load_model(path, compile=False)`; class order is in `models/densenet121_class_names.json`.

## Quick start

TensorFlow 2.10, Python 3.10 (Windows, GPU).

```
python scripts/verify_index.py --data-dir <path to OASIS Data folder>
python scripts/build_cache.py  --data-dir <path> --cache-dir <local cache folder>
python scripts/train.py --exp configs/experiments/I0_ce.json --seed 1 --smoke --out results/smoke
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

The MRI images are not included. OASIS data are available from [oasis-brains.org](https://www.oasis-brains.org/) under its data use terms.
