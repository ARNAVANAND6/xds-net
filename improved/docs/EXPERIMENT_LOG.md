# Experiment log (every modification and run)

| When (2026-11-29) | What | Why / note |
|---|---|---|
| 05:0x | Splits created (`splits/`, seed 42), assertions passed | 53 test, 52 val, 242 train subjects |
| 05:0x-05:31 | Raw and skull-stripped caches built outside OneDrive | resize 496x248 -> 224x224 as in the original (anisotropic) |
| 05:36 | TF 2.10 runs on the RTX 5060 only after JIT compiling kernels (about 26 min once); cache enlarged to 4 GB | GPU and CPU logits agree to 2.6e-6 |
| 05:50 | Validation during training uses every 3rd slice (checkpoint monitor only) | final metrics use all slices |
| 05:58 | Queue started: imbalance, leak, arch, finetune, input, bench | `scripts/04_queue.py` |
| 06:24-17:45 | Machine slept (lid) and hibernated; A_weighted interrupted at epoch 4 and resumed by the OS | timings of A_weighted invalid; use median epoch time |
| 18:15-18:30 | Laptop on battery (6 %), later on charger | throughput and timings vary; report medians only |

Protocol decisions (fixed before looking at test results)
1. Training uses a random 12,000-image sample per epoch (fresh each epoch), 6 head + up to 8 fine-tune epochs. The original used
   60,505 images per epoch; near-duplicate slices make the larger epoch unnecessary. This is a compute compromise.
2. Checkpoint metric: validation slice macro ROC-AUC (threshold-free, comparable across losses), classes present in validation.
3. Configuration selection uses validation subject-level macro-F1, balanced accuracy and MCC (three classes: Moderate has no validation subject).
4. Test set (53 subjects) is read once, after `configs/selection.json` is frozen.
5. Moderate Dementia (2 subjects) is anecdotal. Three-class (ND / VMD / CDR>=1) and binary results are the primary summaries.
6. Four-class results are still reported because the research question is four-stage.
7. Image-level split run (`L_image_split`) exists only to quantify leakage and is never a result.

## Incidents
- 06:24-17:45: lid closed, machine slept then hibernated; A_weighted interrupted at epoch 4, resumed by OS. Its timing is invalid.
- 19:0x: A_balanced failed at the final checkpoint reload (Keras `.h5` order depends on trainable flags; the best epoch was in stage 1,
  the model state was unfrozen). Fixed with name-keyed `.npz` checkpoints. A_ce/A_weighted/A_focal had their best epoch in stage 2 and
  were verified consistent (final full-validation AUC within 0.003 of the monitored value).
  Runs started with the old code and not affected: A_ce, A_weighted, A_focal, L_image_split (if it finishes). Failed runs are retried.
- Training throughput varied with laptop power state (battery versus charger), so only median epoch times are reported.
- 20:52: B_cbam crashed with CUDA_ERROR_OUT_OF_MEMORY (shared GPU / low system memory); retried in the second queue.
- Same-seed repeats diverge after the first epoch (C_frozen vs A_ce stage 1): GPU training is not bit-reproducible; the spread is a lower
  bound on noise and is reported with seeds 42-44.
- 21:13: C_all crashed (cuDNN execution failure) with about 1.2 GB RAM free; queue now retries failed runs up to 3 times.
- 21:15: D_brain failed the same way. Queue stopped; GPU verified correct afterwards (logit difference 1.8e-6). Runs now wait for 8 GB free
  commit before starting. Cause not proven; memory pressure (other apps) is the working hypothesis.
- 21:22: confirmed cause: host out of commit memory (ArrayMemoryError for 1.5 MiB in A_balanced attempt 1; another application held 17 GB).
  Runs now wait without limit for 11 GB free commit.
- 2026-12-01 10:0x: memory freed, queue resumed by itself (A_balanced attempt 2). Added a guard to `05_one.py`: runs whose ImageNet weights are
  not on disk exit (rc 3) instead of letting Keras download them, because the download has not been approved. Affects E_resnet50,
  E_effnetb0 and E_mobilenetv2 only; they stay pending until approval.
