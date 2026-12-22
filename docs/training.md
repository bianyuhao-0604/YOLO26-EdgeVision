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

## Fine-tuning outcome

The current fine-tuning experiment did **not** improve overall accuracy:

- mAP50-95: 0.408 baseline → 0.39825 fine-tuned, a decrease of approximately 0.010.
- mAP50: 0.569 baseline → 0.55832 fine-tuned.
- The best fine-tuned checkpoint is epoch 1; later epochs decline, reaching 0.38974 at epoch 11.

Possible topics for a controlled follow-up are the 10% training subset, learning rate schedule, early stopping, augmentation, and per-class/small-object errors. These are hypotheses, not established causes. The official baseline remains the accuracy reference for future deployment comparisons.

`runs/exp03_coco_finetune/` contains only `args.yaml` and is not counted as a completed result.

## Reproduction commands

The following commands document the existing Ultralytics workflow. They were **not executed** during repository reorganization. Use a new experiment name for each run and never point export or training output at an artifact that must be preserved.

Baseline validation:

```bash
yolo detect val model=weights/yolo26n.pt data=configs/coco_local.yaml imgsz=640 batch=8 device=0 project=runs name=baseline_reproduction
```

Fine-tuning configuration corresponding to EXP-03:

```bash
yolo detect train model=weights/yolo26n.pt data=configs/coco_local.yaml fraction=0.1 epochs=30 patience=10 batch=8 imgsz=640 device=0 workers=0 optimizer=AdamW lr0=0.00005 weight_decay=0.0005 warmup_epochs=1 close_mosaic=5 seed=42 deterministic=True save_period=5 project=runs name=finetune_reproduction
```

Candidate evaluation:

```bash
yolo detect val model=runs/finetune_reproduction/weights/best.pt data=configs/coco_local.yaml imgsz=640 batch=8 device=0 project=runs name=finetune_reproduction_val
```

A future model-selection report should preserve evaluation arguments, environment versions, per-class AP, small/medium/large AP, and PT/ONNX results under one controlled configuration.
