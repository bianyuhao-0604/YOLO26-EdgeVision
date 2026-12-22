# Architecture

## Current implemented pipeline

```mermaid
flowchart LR
    A[COCO 2017 / COCO128] --> B[Ultralytics YOLO26n]
    B --> C[PyTorch checkpoints in runs]
    C --> D[Deployment PT models]
    D --> E[Fixed-shape ONNX]
    E --> F[ONNX Runtime CPU]
    F --> G[Detections and annotated images]
```

The implemented inference path is `inference/onnx_detector.py`. Its `ONNXDetector` owns the ONNX Runtime session and exposes preprocessing, inference, postprocessing, drawing, and timing.

## Inference contract

- Input: an OpenCV BGR image.
- Preprocessing: aspect-ratio resize, centered LetterBox with value 114, BGR to RGB, HWC to NCHW, float32 normalization, batch dimension.
- Model input: `images`, shape `[1, 3, 640, 640]`, float32.
- Model output: `output0`, shape `[1, 1000, 6]`, float32.
- Output columns: `x1, y1, x2, y2, confidence, class_id`.
- Postprocessing: finite-value and confidence filtering, removal of padding and resize scale, clipping to the source image, invalid-box filtering, class-name lookup.
- Returned detections use original-image `xyxy` coordinates. Timing is split into preprocessing, runtime inference, postprocessing, and total milliseconds.
- The exported graph has `end2end=True`; Python does not apply a second NMS stage.

The two current ONNX models expose the same IO signature and COCO 80-class mapping.

## Directory responsibilities

| Path | Responsibility | Status |
|---|---|---|
| `configs/` | Dataset configuration | Implemented |
| `training/dataset_check.py` | Dataset integrity inspection | Implemented |
| `scripts/visualize_labels.py` | Ground-truth visualization | Implemented |
| `inference/` | ONNX Runtime inference | Implemented |
| `deployment/models/` | Local PT and ONNX artifacts | Implemented locally; ignored by Git |
| `assets/` | Selected sample and result images | Implemented |
| `tests/` | Lightweight unit and ONNX integration tests | Implemented |
| `export/` | Future reproducible export tooling | Planned |
| `benchmarks/` | Future controlled latency/accuracy benchmarks | Planned |
| `backend/` | Future FastAPI service | Planned |
| `frontend/` | Future PyQt6 client | Planned |

## Planned edge system

```mermaid
flowchart LR
    A[Camera on Jetson] --> B[Capture worker]
    B --> C[TensorRT detector]
    C --> D[Latest-frame detection state]
    D --> E[FastAPI REST / WebSocket]
    E --> F[PyQt6 desktop client]
```

This design is a development target. TensorRT inference, camera streaming, FastAPI, and PyQt6 are not implemented or hardware-tested in the current repository. A future implementation should keep the same detection dictionary and original-image coordinate contract used by `ONNXDetector`.
