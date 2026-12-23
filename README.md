# Hanwoo face identification and incremental learning

This repository contains the code for the experiments in the revised manuscript. Image data, annotations, crosswalk tables, and trained weights are not distributed here.

## Code layout

| Directory | Role |
|---|---|
| `data-preparation/detection-and-crops/` | Build the detector dataset, train YOLOv8n, make face crops, and evaluate detection. |
| `models/embedding-and-losses/` | Define MobileNetV3-Small embeddings, ArcFace, SupCon, and anchor-excluded prototype loss. |
| `experiments/initial-identification/` | Train and evaluate the initial 40-cattle model. |
| `experiments/incremental-learning/reference-replay/` | Run Replay with eight tasks of four new cattle. |
| `experiments/incremental-learning/method-comparison-25-epochs/` | Run Frozen prototype, New-only, Distillation, and Cumulative joint. |
| `experiments/incremental-learning/method-comparison-1500-updates/` | Compare Replay, New-only, and Distillation at 1,500 optimizer updates. |
| `experiments/incremental-learning/chunk-size-and-registration-order/` | Test chunk sizes at 25 epochs per task and registration orders. |
| `experiments/incremental-learning/chunk-size-1500-updates/` | Test five chunk sizes at 1,500 total optimizer updates. |
| `experiments/incremental-learning/shared/` | Shared input, gallery, training setup, evaluation, audit, and summary functions. |
| `experiments/noon-evening-evaluation/` | Calculate noon and evening recognition and similarity metrics. |
| `analysis/statistical-tests/` | Calculate statistical tests and confidence intervals from saved results. |
| `configs/registration-orders/` | O1–O4 registration-order definitions. |

## Runtime and private inputs

The experiments reported in the manuscript used Python 3.12.13, PyTorch 2.11.0, CUDA 12.8, and an NVIDIA GeForce RTX 5080. The pinned `requirements.txt` lists the latest packages checked on 2026-12-23 in a separate Python 3.12 CPU environment. Saved-checkpoint evaluation and statistical analysis ran in that environment; full GPU training was not repeated. Rank-1 matched the manuscript environment, while Macro-F1 and Macro-AP shifted slightly under the newer CPU stack. Use the manuscript software environment when exact reported values are required.

The prepared source directory must contain `manifests/identification_crop_manifest.csv` and `representative_view_crosswalk_gate/base_memory_representative3_crosswalk.csv` and `representative3_crosswalk.csv`. The data-view directory must contain `train`, `val`, `test`, `representative_view`, `incremental_pool`, `incremental_test`, and `corss-session robustness test`. The last spelling is the directory name used by the experiment code. Paths recorded in manifests and crosswalks must resolve on the running machine.

Run the following setup in PowerShell at the repository root. All outputs and caches stay under this repository and are excluded by `.gitignore`.

```powershell
$repo = (Resolve-Path .).Path
$outputs = Join-Path $repo 'outputs'
$env:HANWOO_SOURCE_DIR = (Resolve-Path (Read-Host 'Prepared source directory')).Path
$env:HANWOO_DATA_VIEW = (Resolve-Path (Read-Host 'Data-view directory')).Path
$env:HANWOO_ORDER_CONFIGS = Join-Path $repo 'configs/registration-orders'
$env:HANWOO_RESULTS_ROOT = $outputs
$env:TORCH_HOME = Join-Path $repo 'cache/torch'
$env:MPLCONFIGDIR = Join-Path $repo 'cache/matplotlib'
$env:LOO_PROTO_SOURCE = 'batch_leave_one_out'
$env:LOO_SUPCON_MODE = 'single_view_embedding'
$env:LOO_MODEL_SELECTION = 'rank1_then_margin'
$env:LOO_INITIALIZATION = 'imagenet'
$env:LOO_BASE_DIR = Join-Path $outputs 'corrected_initial_comparison/full_batch_single'
```

## 1. Detector and initial identification

To prepare and train the detector, place `yolov8n.pt` in `data-preparation/detection-and-crops/`, then run:

```powershell
$detector = Join-Path $repo 'data-preparation/detection-and-crops'
$env:HANWOO_RAW_DATA_DIR = (Resolve-Path (Read-Host 'Annotated detector source directory')).Path
python (Join-Path $detector 'build_detector_dataset.py')
python (Join-Path $detector 'train_detector.py')
python (Join-Path $detector 'crop_identification_dataset.py')
```

The initial model uses 100 epochs, a batch of eight identities with four images each, ArcFace, single-view SupCon, and a mini-batch anchor-excluded prototype loss. The checkpoint is selected on validation Rank-1 with cosine margin as the tie-breaker. Train it with:

```powershell
$initial = Join-Path $repo 'experiments/initial-identification'
$env:LOO_OUTPUT = $env:LOO_BASE_DIR
$env:LOO_LOSS_ARM = 'full'
$env:LOO_SEED = '42'
python (Join-Path $initial 'train_identification_loo.py')
```

Table 3 uses three representative gallery images per initial ID (120 total) and 1,240 RQ test queries. Rank-1, Macro-F1, and Macro-AP use the same gallery and query set. Evaluate an existing checkpoint without training:

```powershell
$checkpoint = (Resolve-Path (Read-Host 'Initial checkpoint file')).Path
$manifest = Join-Path $env:HANWOO_SOURCE_DIR 'manifests/identification_crop_manifest.csv'
$crosswalk = Join-Path $env:HANWOO_SOURCE_DIR 'representative_view_crosswalk_gate/base_memory_representative3_crosswalk.csv'
python (Join-Path $initial 'evaluate_initial_checkpoint.py') --checkpoint $checkpoint --manifest $manifest --gallery representative3 --crosswalk $crosswalk --output (Join-Path $outputs 'initial_evaluation/table3_representative3')
```

## 2. Incremental method comparison

The reference Replay condition registers IDs 41–72 in eight tasks, with three registered images per identity and 25 epochs per task.

```powershell
$replayScript = Join-Path $repo 'experiments/incremental-learning/reference-replay/incremental_loo.py'
$replay = Join-Path $outputs 'corrected_incremental_batch_20261210'
python $replayScript audit --output $replay
foreach ($seed in 101,202,303,404) {
  python $replayScript run --output $replay --experiment proposed --method replay --registration representative3 --seed $seed
}
$methodsScript = Join-Path $repo 'experiments/incremental-learning/method-comparison-25-epochs/incremental_methods_batch.py'
$methods = Join-Path $outputs 'corrected_incremental_methods_20261210'
python $methodsScript run --output $methods --experiment method_comparison --method frozen_prototype --registration representative3 --seed 0
foreach ($method in 'new_only','distillation','cumulative_joint') {
  foreach ($seed in 101,202,303,404) {
    python $methodsScript run --output $methods --experiment method_comparison --method $method --registration representative3 --seed $seed
  }
}
```

The update-matched comparison uses 1,500 optimizer updates across eight tasks. Replay uses 24 image slots per update; New-only and Distillation use 12.

```powershell
$matchedScript = Join-Path $repo 'experiments/incremental-learning/method-comparison-1500-updates/incremental_step_matched_batch.py'
$matched = Join-Path $outputs 'corrected_incremental_matched_20261210'
foreach ($method in 'replay','new_only','distillation') {
  foreach ($seed in 101,202,303,404) {
    python $matchedScript run --output $matched --experiment matched_1500 --method $method --registration representative3 --seed $seed
  }
}
```

## 3. Chunk size and registration order

S4 and O0 use the reference Replay runs. O1–O4 read the JSON files in `configs/registration-orders/`.

```powershell
$sensitivityScript = Join-Path $repo 'experiments/incremental-learning/chunk-size-and-registration-order/incremental_sensitivity_batch.py'
$sensitivity = Join-Path $outputs 'corrected_chunk_order_stage5_20261210'
foreach ($size in 2,8,16,32) {
  foreach ($seed in 101,202,303,404) {
    python $sensitivityScript run --output $sensitivity --experiment "controlled_group_s$size" --method replay --registration representative3 --seed $seed
  }
}
$chunkScript = Join-Path $repo 'experiments/incremental-learning/chunk-size-1500-updates/incremental_chunk_matched_batch.py'
$chunkMatched = Join-Path $outputs 'corrected_chunk_matched_five_20261218'
foreach ($size in 2,4,8,16,32) {
  foreach ($seed in 101,202,303,404) {
    python $chunkScript run --output $chunkMatched --experiment "controlled_group_matched_s$size" --method replay --registration representative3 --seed $seed
  }
}
foreach ($order in 1,2,3,4) {
  foreach ($seed in 101,202,303,404) {
    python $sensitivityScript run --output $sensitivity --experiment "registration_order_o$order" --method replay --registration representative3 --seed $seed
  }
}
```

## 4. Noon and evening evaluation

```powershell
$env:HANWOO_DETECTOR_LABELS_DIR = (Resolve-Path (Read-Host 'Detector image and XML root')).Path
$env:HANWOO_DETECTOR_CROPS_DIR = (Resolve-Path (Read-Host 'Incremental crop root')).Path
python (Join-Path $detector 'prepare_detector_eval.py')
python (Join-Path $detector 'run_detector_eval.py')
python $replayScript nts --output $replay
$evening = Join-Path $repo 'experiments/noon-evening-evaluation'
$env:HANWOO_REPLAY_OUTPUT = $replay
$env:HANWOO_EVENING_OUTPUT = Join-Path $outputs 'section34_evening_metrics_20261219'
python (Join-Path $evening 'calculate_evening_metrics.py')
python (Join-Path $evening 'summarize_evening_metrics.py')
```

## 5. Supplementary experiments and statistics

Table S1 compares Representative-3 with Random-3. Table S2 evaluates each initial loss arm with the full 998-image ADR training gallery and 1,240 RQ queries.

```powershell
$selection = Join-Path $outputs 'corrected_sensitivity_stage5_20261210'
foreach ($seed in 101,202,303,404) {
  python $replayScript run --output $selection --experiment registration_comparison --method replay --registration random3 --seed $seed
}
foreach ($arm in 'arcface','arcface_supcon','arcface_proto') {
  $env:LOO_LOSS_ARM = $arm
  $env:LOO_OUTPUT = Join-Path $outputs "initial_ablation/$arm"
  python (Join-Path $initial 'train_identification_loo.py')
}
$env:LOO_LOSS_ARM = 'full'
$env:LOO_OUTPUT = $env:LOO_BASE_DIR
foreach ($arm in 'arcface','arcface_supcon','arcface_proto') {
  $armCheckpoint = Join-Path $outputs "initial_ablation/$arm/best.pt"
  python (Join-Path $initial 'evaluate_initial_checkpoint.py') --checkpoint $armCheckpoint --manifest $manifest --gallery full_train --output (Join-Path $outputs "initial_evaluation/s2_$arm")
}
python (Join-Path $initial 'evaluate_initial_checkpoint.py') --checkpoint (Join-Path $env:LOO_BASE_DIR 'best.pt') --manifest $manifest --gallery full_train --output (Join-Path $outputs 'initial_evaluation/s2_full')
python (Join-Path $repo 'analysis/statistical-tests/analyze.py')
```

The statistical output includes Bonferroni-adjusted simultaneous 95% paired-t intervals for the ten registration-order AIA comparisons and an exploratory two-sided exact sign-flip test over the four matched noon/evening Macro-AP values.
