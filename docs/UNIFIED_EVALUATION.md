# Unified COCO 2017 Evaluation

## Configuration and provenance

All four evaluations used `training/evaluate.py`, COCO val2017 (5,000 images), 640-pixel inputs, Ultralytics 8.4.231, Python 3.11.6, and PyTorch 2.14.1+cu126. PT used batch 8 on an RTX 4060 Laptop GPU. Fixed-shape ONNX used batch 1 with ONNX Runtime 1.32.0 CPUExecutionProvider. Confidence and IoU overrides were left at Ultralytics defaults.

The PT reports were regenerated with new `*_complete.json` paths so area AP could be extracted directly from `results.area_ap`. No training was performed and no original report was overwritten.

| Model | Batch/device | mAP50 | mAP50-95 | AP75 | AP small | AP medium | AP large |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline PT | 8 / RTX 4060 | 0.568576 | 0.408037 | 0.443122 | 0.211854 | 0.448544 | 0.589121 |
| Fine-tuned PT | 8 / RTX 4060 | 0.558596 | 0.398544 | 0.433197 | 0.204524 | 0.438879 | 0.578427 |
| Baseline ONNX | 1 / CPU | 0.558169 | 0.402782 | 0.436473 | 0.197796 | 0.442315 | 0.583630 |
| Fine-tuned ONNX | 1 / CPU | 0.546313 | 0.389176 | 0.421563 | 0.189417 | 0.429304 | 0.567708 |

Primary JSON reports:

- `runs/unified_evaluation/baseline_pt_complete.json`
- `runs/unified_evaluation/finetune_pt_complete.json`
- `runs/unified_evaluation/baseline_onnx.json`
- `runs/unified_evaluation/finetune_onnx.json`

Reports include model SHA256, environment, evaluation arguments, per-class mAP50-95, area AP, and artifact directories. Raw reports and prediction JSON remain local and ignored by Git.

## Fine-tuning result

Fine-tuned PT changes relative to baseline PT:

- mAP50: -0.00998
- mAP50-95: -0.00949
- AP75: -0.00992
- AP small: -0.00733
- AP medium: -0.00966
- AP large: -0.01069

The current fine-tuning run does not improve overall accuracy. The reduction affects small, medium, and large objects. Per-class mAP50-95 analysis shows the largest decreases for parking meter (-0.02972), suitcase (-0.02799), pizza (-0.02796), and refrigerator (-0.02598). Snowboard improves by 0.01326, broccoli by 0.00639, and handbag by 0.00323, but these isolated gains do not offset the broader decline.

Possible follow-ups include controlled changes to training fraction, learning rate, augmentation, and class-specific errors. These are hypotheses for future experiments, not established causes.

## PT and ONNX differences

| Comparison | mAP50 difference | mAP50-95 difference | AP75 difference |
|---|---:|---:|---:|
| Baseline ONNX − baseline PT | -0.01041 | -0.00525 | -0.00665 |
| Fine-tuned ONNX − fine-tuned PT | -0.01228 | -0.00937 | -0.01163 |

The current FP32 ONNX results are below PT for both model weights. Batch size, execution backend, preprocessing, and runtime/NMS behavior differ between the two evaluation paths, so the table does not establish a single root cause. A useful next analysis is a fixed-image comparison of raw outputs, boxes, confidence values, and preprocessing before changing models.

## Selected curves

| Baseline PT | Fine-tuned PT |
|---|---|
| ![Baseline PT COCO PR](../assets/results/baseline_pt_coco2017_pr_curve.png) | ![Fine-tuned PT COCO PR](../assets/results/finetune_pt_coco2017_pr_curve.png) |

| Baseline ONNX | Fine-tuned ONNX |
|---|---|
| ![Baseline ONNX COCO PR](../assets/results/baseline_onnx_coco2017_pr_curve.png) | ![Fine-tuned ONNX COCO PR](../assets/results/finetune_onnx_coco2017_pr_curve.png) |

## Reproduction

Use new report names for each run:

```bash
python -m training.evaluate --model weights/yolo26n.pt --data configs/coco_local.yaml --output runs/evaluations/baseline_pt.json --device 0 --batch 8
python -m training.evaluate --model deployment/models/yolo26n_coco_finetune.pt --data configs/coco_local.yaml --output runs/evaluations/finetune_pt.json --device 0 --batch 8
python -m training.evaluate --model deployment/models/yolo26n_baseline.onnx --data configs/coco_local.yaml --output runs/evaluations/baseline_onnx.json --device cpu --batch 1
python -m training.evaluate --model deployment/models/yolo26n_coco_finetune.onnx --data configs/coco_local.yaml --output runs/evaluations/finetune_onnx.json --device cpu --batch 1
```

No COCO download is required on the prepared Windows machine.
