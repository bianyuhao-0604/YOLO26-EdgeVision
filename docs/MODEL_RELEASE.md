# Model Release Plan

No model release has been uploaded. PT and ONNX artifacts remain local and are excluded from Git history.

## Proposed assets

| Asset | Size in bytes | SHA256 |
|---|---:|---|
| `yolo26n_baseline.pt` | 5,544,453 | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| `yolo26n_coco_finetune.pt` | 5,496,773 | `0accfd23b28b6171ad99b2d5143bba27eb45b4f6500249cda2854d0e836f428e` |
| `yolo26n_baseline.onnx` | 9,941,878 | `14ff453ea7bc17e68ebccc4112fb937b3adc57faa3c4e4e6bcb99ebcc6e232aa` |
| `yolo26n_coco_finetune.onnx` | 9,941,840 | `9dbdac91558d6f2fe57d2ed7bc9fb9b9594c1330687e604e5d13792e8757b1af` |

The same hashes are available in `deployment/SHA256SUMS`.

## Provenance

- Baseline PT: official YOLO26n weights, identical to `weights/yolo26n.pt`.
- Fine-tuned PT: identical to `runs/exp03_coco_finetune-2/weights/best.pt`.
- Export: Ultralytics 8.4.231, opset 17, fixed input `[1,3,640,640]`, end-to-end output `[1,1000,6]` float32.
- Classes: COCO 80 classes embedded in ONNX metadata.

## Evaluation status

Historical user records report baseline mAP50 0.569 and mAP50-95 0.408 on COCO val2017. The fine-tuned best epoch 1 record reports mAP50 0.55832 and mAP50-95 0.39825. The fine-tuned model is an experimental checkpoint and does not outperform the baseline.

Full COCO val2017 evaluation has completed with new JSON reports:

| Model | Batch/device | mAP50 | mAP50-95 | AP75 |
|---|---|---:|---:|---:|
| Baseline PT | 8 / RTX 4060 | 0.568576 | 0.408037 | 0.443122 |
| Fine-tuned PT | 8 / RTX 4060 | 0.558596 | 0.398544 | 0.433197 |
| Baseline ONNX | 1 / CPU | 0.558169 | 0.402782 | 0.436473 |
| Fine-tuned ONNX | 1 / CPU | 0.546313 | 0.389176 | 0.421563 |

The fine-tuned model remains an experimental checkpoint and does not outperform the baseline. Full provenance and area AP are documented in `docs/UNIFIED_EVALUATION.md`. Raw reports remain local under `runs/unified_evaluation/` and should be attached to a release only after a size/privacy review.

## Release checklist

- [ ] Review Ultralytics and model redistribution licenses.
- [ ] Include this document and `deployment/SHA256SUMS`.
- [ ] Include model source, training configuration, ONNX IO, and evaluation reports.
- [ ] Mark the fine-tuned model as experimental.
- [ ] Verify uploaded asset hashes in a fresh download.
- [ ] Do not include COCO data, TensorRT engines, virtual environments, or experiment caches.
