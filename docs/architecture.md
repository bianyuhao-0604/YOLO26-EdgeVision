# Architecture

## Implemented pipeline

```mermaid
flowchart LR
    A[COCO 2017 / COCO128] --> B[Ultralytics YOLO26n]
    B --> C[PyTorch checkpoints in runs]
    C --> D[Deployment PT models]
    D --> E[Fixed-shape ONNX]
    E --> F[ONNX Runtime CPU]
    F --> G[Detections and annotated images]
    D --> H[TensorRT FP32/FP16 engines]
    H --> I[Jetson camera and FastAPI]
    I --> J[PyQt6 desktop client]
```

The verified ONNX path remains `inference/onnx_detector.py`. TensorRT, camera, backend, and frontend code are implemented locally, but Jetson execution and physical-camera streaming are NOT TESTED.

## Inference contract

- Input: an OpenCV BGR image.
- Preprocessing: aspect-ratio resize, centered LetterBox with value 114, BGR to RGB, HWC to NCHW, float32 normalization, batch dimension.
- Model input: `images`, shape `[1, 3, 640, 640]`, float32 for current ONNX models.
- Model output: `output0`, shape `[1, 1000, 6]`, float32.
- Output columns: `x1, y1, x2, y2, confidence, class_id`.
- Postprocessing: finite-value and confidence filtering, removal of padding and resize scale, clipping to the source image, invalid-box filtering, class-name lookup.
- Returned detections use original-image `xyxy` coordinates. Timing is split into preprocessing, runtime inference, postprocessing, and total milliseconds.
- The exported graph has `end2end=True`; Python does not apply a second NMS stage.

`inference/preprocess.py` and `inference/postprocess.py` provide the same operations for TensorRT. Equivalence tests compare them with the original ONNX implementation. `inference/base_detector.py` defines the structural `Detector.infer` protocol; `ONNXDetector` and `TensorRTDetector` satisfy it.

## Directory responsibilities

| Path | Responsibility | Validation |
|---|---|---|
| `configs/` | Dataset configuration | Path resolution verified |
| `training/dataset_check.py` | Dataset integrity inspection | COCO128 executed |
| `training/evaluate.py` | Unified PT/ONNX evaluation and JSON provenance | Unit tests and COCO128 PT/ONNX evaluation |
| `training/train.py` | Safe training wrapper and manifest | Unit tests and dry-run; no training executed |
| `export/export_onnx.py` | Temporary-copy ONNX export | Real export and overwrite-refusal test |
| `export/build_engine.py` | FP32/FP16 `trtexec` wrapper | Unit tests and dry-run; Jetson NOT TESTED |
| `inference/` | ONNX and TensorRT inference contracts | Real ONNX tests; fake TensorRT/CUDA tests |
| `benchmarks/` | Warm-up, repeated timing, P50/P95 reports | Real ONNX CPU microbenchmark; TensorRT NOT TESTED |
| `deployment/jetson/camera_demo.py` | Latest-frame camera demo | Fake-camera tests; hardware NOT TESTED |
| `backend/` | Detection service, REST and WebSocket JPEG stream | Service tests, FastAPI tests, real Uvicorn health/status |
| `frontend/` | PyQt6 client and protocol | Protocol, worker and offscreen GUI tests; live stream NOT TESTED |
| `deployment/models/` | Local PT and ONNX artifacts | Preserved locally; ignored by Git |
| `assets/` | Selected sample and result images | Local links verified |
| `tests/` | Unit and integration tests | See `docs/development_log.md` |

## Edge data flow

```mermaid
flowchart LR
    A[Camera on Jetson] --> B[LatestFrameCamera]
    B --> C[DetectionService]
    C --> D[TensorRTDetector]
    D --> E[Latest detection state]
    E --> F[FastAPI REST / WebSocket]
    F --> G[WebSocketWorker]
    G --> H[PyQt6 drawing and display]
```

`DetectionService` owns the detector, camera, worker thread, and latest detection state. FastAPI sends JPEG plus detection metadata. The frontend decodes frames in a `QThread`, draws boxes using the shared detection contract, and updates Qt widgets on the GUI thread. Service shutdown releases camera and detector resources.

## Validation boundary

Real Windows tests cover ONNX inference, safe export, COCO128 evaluation, repeated CPU microbenchmarks, FastAPI REST/WebSocket, and offscreen Qt behavior. TensorRT engines, Jetson CUDA execution, physical cameras, live service/video integration, long-running stability, and hardware FPS remain NOT TESTED.
