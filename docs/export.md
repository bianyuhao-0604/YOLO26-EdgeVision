# ONNX Export and Inference

## Existing artifacts

Both deployment ONNX files were exported with Ultralytics 8.4.231 and pass `onnx.checker`:

| Property | Value |
|---|---|
| Opset | 17 |
| Input | `images`: `[1, 3, 640, 640]`, float32 |
| Output | `output0`: `[1, 1000, 6]`, float32 |
| Output columns | `x1, y1, x2, y2, confidence, class_id` |
| Dynamic axes | No |
| End-to-end head | `end2end=True` |
| Classes | COCO 80 classes in model metadata |

The output is already in end-to-end detection form. The Python postprocessor does not apply another NMS operation.

## Safe export wrapper

Use the module entry point so repository imports resolve correctly:

```bash
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17 --dry-run
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17
```

The wrapper copies the source PT into a temporary directory, exports there, and creates the destination with exclusive-create semantics. Existing ONNX or manifest files are rejected. The manifest records source/output SHA256, export configuration and environment.

A real wrapper export was verified at `runs/verification/export/baseline_verification.onnx`. The source PT hash remained unchanged, ONNX checker passed, output remained `[1,1000,6]` float32 with five detections on `assets/demo/bus.jpg`, and a repeated export was rejected without changing the destination hash. This new verification artifact is local and ignored by Git.

## Safe export workflow

Ultralytics writes the ONNX next to the source PT. Copy the PT to a new ignored working directory before exporting so the verified deployment models cannot be overwritten. PowerShell example:

```powershell
New-Item -ItemType Directory -Force export\artifacts
Copy-Item deployment\models\yolo26n_coco_finetune.pt export\artifacts\candidate.pt
yolo export model=export/artifacts/candidate.pt format=onnx imgsz=640 batch=1 dynamic=False simplify=True opset=17 nms=False
```

Record the actual output signature and metadata after every export. Export flags alone do not describe the resulting graph.

Validation:

```bash
python -c "import onnx; m=onnx.load('export/artifacts/candidate.onnx'); onnx.checker.check_model(m); print('ONNX OK')"
python -c "import onnxruntime as o; s=o.InferenceSession('export/artifacts/candidate.onnx',providers=['CPUExecutionProvider']); print([(i.name,i.shape,i.type) for i in s.get_inputs()]); print([(o.name,o.shape,o.type) for o in s.get_outputs()])"
```

## ONNX Runtime inference

Run from the repository root:

```bash
python inference/onnx_detector.py --model deployment/models/yolo26n_baseline.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_baseline_result.jpg
python inference/onnx_detector.py --model deployment/models/yolo26n_coco_finetune.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_finetune_result.jpg
```

The current implementation explicitly uses `CPUExecutionProvider`. It reports preprocessing, inference, postprocessing, and total time. These single-image measurements are smoke-test information, not a controlled performance benchmark.

## Tests

```bash
python -m unittest discover -s tests -v
```

Unit tests cover preprocessing and postprocessing. ONNX integration tests run only when both local models and `assets/demo/bus.jpg` are present; otherwise they are skipped. No COCO dataset is required by the test suite.
