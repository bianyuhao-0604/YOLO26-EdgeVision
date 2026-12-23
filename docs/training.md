# Training and Evaluation

## Dataset

The project uses COCO 2017 with 80 detection classes. The local lists contain 118,287 training images and 5,000 validation images. User-provided dataset records report 117,266 training label files and 4,952 validation label files; those two counts were not recalculated during reorganization.

`configs/coco_local.yaml` uses the portable Ultralytics dataset path `coco`. Run commands from the repository root so it resolves to `datasets/coco`.

Dataset checks never enable automatic download:

```bash
python training/dataset_check.py --data coco128.yaml
python training/dataset_check.py --data configs/coco_local.yaml
python scripts/visualize_labels.py
```

The visualization script opens an OpenCV window and writes `assets/annotation_sample.jpg`. It currently uses COCO128.

## Experiment evidence

| Experiment | Training data and configuration | Validation | Result | Source |
|---|---|---|---|---|
| COCO128 smoke | COCO128, 1 epoch, batch 8, 640 | COCO128 | mAP50 0.65039; mAP50-95 0.48428 | `runs/detect/runs/coco128_smoke/results.csv` |
| EXP-00 official baseline | Official YOLO26n weights | User record: COCO val2017 | mAP50 0.569; mAP50-95 0.408 | User record plus `runs/exp00_baseline/` artifacts; no `args.yaml` or summary |
| EXP-02 pilot | COCO fraction 0.1, 2 epochs, auto optimizer, batch 8, 640 | COCO val2017 | mAP50 0.55114; mAP50-95 0.39137 | `runs/exp02_coco_pilot/` |
| EXP-03 fine-tune | COCO fraction 0.1, AdamW, lr0 5e-5, batch 8, 640, seed 42 | COCO val2017 | Best epoch 1: mAP50 0.55832; mAP50-95 0.39825 | `runs/exp03_coco_finetune-2/results.csv` |

The baseline record additionally reports AP75 0.443, AP small 0.212, AP medium 0.449, and AP large 0.589. The fine-tuning record additionally reports AP75 0.433. These values come from user-provided experiment notes, not a new calculation.

COCO128 smoke results are not comparable with full COCO validation. The baseline directory lacks its original evaluation arguments, so even the EXP-00/EXP-03 comparison should be read with that provenance limitation.

## Full COCO unified evaluation

The new wrapper has completed baseline/fine-tuned PT and ONNX evaluation on all 5,000 COCO val2017 images:

| Model | Batch/device | mAP50 | mAP50-95 | AP75 | Report |
|---|---|---:|---:|---:|---|
| Baseline PT | 8 / RTX 4060 | 0.568576 | 0.408037 | 0.443122 | `runs/unified_evaluation/baseline_pt_complete.json` |
| Fine-tuned PT | 8 / RTX 4060 | 0.558596 | 0.398544 | 0.433197 | `runs/unified_evaluation/finetune_pt_complete.json` |
| Baseline ONNX | 1 / CPU | 0.558169 | 0.402782 | 0.436473 | `runs/unified_evaluation/baseline_onnx.json` |
| Fine-tuned ONNX | 1 / CPU | 0.546313 | 0.389176 | 0.421563 | `runs/unified_evaluation/finetune_onnx.json` |

Fine-tuned PT decreases mAP50-95 by 0.00949 and mAP50 by 0.00998 relative to baseline PT. Baseline ONNX is 0.00525 below baseline PT in mAP50-95; fine-tuned ONNX is 0.00937 below fine-tuned PT. Detailed area AP and limitations are in `docs/UNIFIED_EVALUATION.md`.

## Fine-tuning outcome

The current fine-tuning experiment did **not** improve overall accuracy:

- mAP50-95: 0.408 baseline → 0.39825 fine-tuned, a decrease of approximately 0.010.
- mAP50: 0.569 baseline → 0.55832 fine-tuned.
- The best fine-tuned checkpoint is epoch 1; later epochs decline, reaching 0.38974 at epoch 11.

Possible topics for a controlled follow-up are the 10% training subset, learning rate schedule, early stopping, augmentation, and per-class/small-object errors. These are hypotheses, not established causes. The official baseline remains the accuracy reference for future deployment comparisons.

`runs/exp03_coco_finetune/` contains only `args.yaml` and is not counted as a completed result.

## Unified evaluation wrapper

`training/evaluate.py` uses the same Ultralytics `val` contract for PT and ONNX. It writes a new JSON report and a new artifact directory, and refuses to overwrite either one. Current fixed-shape ONNX models require `--batch 1`.

```bash
python -m training.evaluate --model weights/yolo26n.pt --data configs/coco_local.yaml --output runs/evaluations/baseline_pt.json --device 0 --batch 8
python -m training.evaluate --model deployment/models/yolo26n_baseline.onnx --data configs/coco_local.yaml --output runs/evaluations/baseline_onnx.json --device cpu --batch 1
python -m training.evaluate --model runs/finetune_reproduction/weights/best.pt --data configs/coco_local.yaml --output runs/evaluations/finetune_pt.json --device 0 --batch 8
python -m training.evaluate --model deployment/models/yolo26n_coco_finetune.onnx --data configs/coco_local.yaml --output runs/evaluations/finetune_onnx.json --device cpu --batch 1
```

Full COCO val2017 evaluation through the new wrapper is **NOT TESTED** in this development stage. The wrapper was executed on local COCO128 without downloading data:

| Model | Batch/device | mAP50 | mAP50-95 | Report |
|---|---|---:|---:|---|
| Baseline PT | 8 / RTX 4060 | 0.653967 | 0.488945 | `runs/verification/evaluation/baseline_pt_coco128_v2.json` |
| Baseline ONNX | 1 / CPU | 0.640725 | 0.477408 | `runs/verification/evaluation/baseline_onnx_coco128_v2.json` |

These are COCO128 smoke results with different execution backends and batch settings. They are not full COCO results and do not establish a general PT/ONNX accuracy difference. Reports include model SHA256, environment, evaluation arguments and per-class mAP50-95. AP small/medium/large remain `not_reported` by this wrapper.

## Reproduction commands

The following commands document the existing Ultralytics workflow. They were **not executed** during repository reorganization. Use a new experiment name for each run and never point export or training output at an artifact that must be preserved.

Baseline validation:

```bash
yolo detect val model=weights/yolo26n.pt data=configs/coco_local.yaml imgsz=640 batch=8 device=0 project=runs name=baseline_reproduction
```

Fine-tuning configuration corresponding to EXP-03, using the safe wrapper:

```bash
python -m training.train --model weights/yolo26n.pt --data configs/coco_local.yaml --run-dir runs/finetune_reproduction --fraction 0.1 --epochs 30 --patience 10 --batch 8 --imgsz 640 --device 0 --workers 0 --optimizer AdamW --lr0 0.00005 --weight-decay 0.0005 --warmup-epochs 1 --close-mosaic 5 --seed 42 --save-period 5 --dry-run
python -m training.train --model weights/yolo26n.pt --data configs/coco_local.yaml --run-dir runs/finetune_reproduction --fraction 0.1 --epochs 30 --patience 10 --batch 8 --imgsz 640 --device 0 --workers 0 --optimizer AdamW --lr0 0.00005 --weight-decay 0.0005 --warmup-epochs 1 --close-mosaic 5 --seed 42 --save-period 5
```

Only the dry-run was executed during development; no training was started. The wrapper rejects an existing run directory and writes a provenance manifest after training.

Candidate evaluation:

```bash
yolo detect val model=runs/finetune_reproduction/weights/best.pt data=configs/coco_local.yaml imgsz=640 batch=8 device=0 project=runs name=finetune_reproduction_val
```

A future model-selection report should preserve evaluation arguments, environment versions, per-class AP, small/medium/large AP, and PT/ONNX results under one controlled configuration.
