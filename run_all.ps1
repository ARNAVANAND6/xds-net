# Full experimental programme, in dependency order. Run from the project folder in the
# plant_disease_env Anaconda prompt:   powershell -ExecutionPolicy Bypass -File run_all.ps1
# Every step skips runs that already finished, so the script can be stopped and re-started.
# Each phase's choice is made by scripts/select.py on VALIDATION metrics only.

$ErrorActionPreference = "Stop"
$DATA = "C:\Users\Arnav Anand\OneDrive\Desktop\Disease Detection\Data"
$SEEDS_SCREEN = @(42)          # raise to @(42,43,44) if time allows: phase decisions become more reliable
$SEEDS_FINAL  = @(42, 43, 44)

function Train($exp, $seeds, $split = "holdout", $folds = @(0)) {
  foreach ($s in $seeds) { foreach ($f in $folds) {
    python scripts/train.py --exp "configs/experiments/$exp.json" --seed $s --split $split --fold $f
    if ($LASTEXITCODE -ne 0) { throw "train failed: $exp seed $s fold $f" } } }
  python scripts/evaluate.py
}

# 0. data checks and cache (once)
python scripts/verify_index.py --data-dir $DATA
python scripts/build_cache.py --data-dir $DATA --cache-dir D:\xdsnet_cache --resize stretch
python scripts/train.py --exp configs/experiments/I0_ce.json --seed 1 --smoke --out results/smoke   # pipeline test

# 1. published model on the subject-level split (the honest baseline)
Train "E0_v4_subject" $SEEDS_FINAL

# 2. class imbalance
foreach ($e in "I0_ce","I1_weighted_ce","I2_sqrt_weighted_ce","I3_focal","I4_balanced_sampling") { Train $e $SEEDS_SCREEN }
python scripts/select.py --phase imbalance

# 3. head / attention
foreach ($e in "A1_light_head","A2_gapgmp_head","A3_se","A4_cbam") { Train $e $SEEDS_SCREEN }
python scripts/select.py --phase architecture

# 4. fine-tuning depth
foreach ($e in "F0_frozen","F2_last120","F3_last250") { Train $e $SEEDS_SCREEN }
python scripts/select.py --phase finetune

# 5. final model, benchmarks, preprocessing ablation (3 seeds each)
Train "FINAL" $SEEDS_FINAL
foreach ($e in "B_densenet121","B_resnet50","B_efficientnetb0","B_mobilenetv2") { Train $e $SEEDS_FINAL }
python scripts/build_cache.py --data-dir $DATA --cache-dir D:\xdsnet_cache --resize pad
Train "FINAL_pad" @(42)

# 6. subject-level 5-fold cross-validation: baseline and final model
Train "E0_v4_subject" @(42) "cv5" @(0,1,2,3,4)
Train "FINAL" @(42) "cv5" @(0,1,2,3,4)

# 7. explainability and tables
python scripts/explain.py --run results/runs/FINAL/holdout/seed42
python scripts/explain.py --run results/runs/E0_v4_subject/holdout/seed42
python scripts/make_tables.py
