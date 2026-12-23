# YOLO26-EdgeVision

[中文文档](README_CN.md)

A traceable YOLO26n computer vision project covering COCO evaluation, ONNX Runtime inference, and validated TensorRT FP32/FP16 deployment on NVIDIA Jetson AGX Orin.

[![Tests](https://github.com/bianyuhao-0604/YOLO26-EdgeVision/actions/workflows/tests.yml/badge.svg)](https://github.com/bianyuhao-0604/YOLO26-EdgeVision/actions/workflows/tests.yml)

## 1. Project Introduction

YOLO26-EdgeVision documents the path from an official YOLO26n detector to ONNX Runtime inference and a validated Jetson TensorRT camera deployment. FastAPI and PyQt6 remain optional remote-interface components. Experiment evidence and measured results are preserved throughout.

The current fine-tuning experiment reduced rather than improved overall COCO accuracy. This result is reported explicitly and used as the basis for future controlled experiments.

## 2. Project Highlights

- Verified baseline and fine-tuned PT/ONNX artifacts with documented provenance.
- Fixed-shape, end-to-end ONNX models with COCO class metadata.
- Independent OpenCV and ONNX Runtime inference with LetterBox, coordinate restoration, class mapping, confidence filtering, drawing, and timing.
- Lightweight unit and integration tests that do not require COCO.
- Experiment reports that distinguish measured artifacts from user-provided historical records.
- Separate Windows and Jetson dependency guidance without exporting an entire environment.

| Capability | Status |
|---|---|
| COCO128 training smoke test | Completed |
| COCO subset training experiments | Completed |
| Baseline/fine-tuned ONNX export | Completed |
| ONNX Runtime single-image inference | Completed and tested |
| Unified PT/ONNX evaluation | Completed on COCO val2017 for baseline/fine-tuned PT and ONNX |
| Safe training and ONNX export wrappers | Implemented; training dry-run and real safe export tested |
| TensorRT FP32 | Validated on Jetson with single-image inference and 500-iteration benchmark |
| TensorRT FP16 | 500-iteration Jetson benchmark completed; accuracy comparison NOT TESTED |
| Jetson camera demo | Physical-camera display and headless runs validated; live GUI streaming NOT TESTED |
| FastAPI backend | Implemented; REST/WebSocket tested with fake service, hardware NOT TESTED |
| PyQt6 GUI | Implemented; offscreen Qt tested, live stream NOT TESTED |
| ONNX Runtime CPU microbenchmark | Completed with 20 warm-up + 100 measured iterations |
| TensorRT/Jetson single-image FPS and latency benchmark | FP32 and FP16 completed on Jetson |

## 3. System Architecture

### Implemented

```mermaid
flowchart LR
    A[COCO 2017] --> B[Ultralytics YOLO26n]
    B --> C[Training checkpoints]
    C --> D[PT deployment models]
    D --> E[End-to-end ONNX]
    E --> F[ONNX Runtime CPU]
    F --> G[Detections and annotated images]
```

### Local Jetson deployment

```mermaid
flowchart LR
    A[Jetson camera] --> B[Capture worker]
    B --> C[TensorRT FP32/FP16]
    C --> D[OpenCV display or headless summary]
    D -. Optional remote interface .-> E[FastAPI and PyQt6]
```

See [docs/architecture.md](docs/architecture.md) for the inference contract and module boundaries.

## 4. Environment

The verified Windows project environment is:

| Component | Version |
|---|---|
| OS | Windows 11 |
| Python | 3.11.6 |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| CUDA build | 12.6 |
| Ultralytics | 8.4.231 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |

Validated Jetson environment: AGX Orin Developer Kit, JetPack 6.2.1, Jetson Linux R36.4.7, Python 3.10.12, CUDA 12.6, TensorRT 10.3.0, and cuda-python 12.6.x. FP32/FP16 inference and physical-camera execution were verified by the project owner.

## 5. Dataset

The project uses COCO 2017 with 80 classes:

| Item | Count |
|---|---:|
| Training images | 118,287 |
| Validation images | 5,000 |
| Training label files | 117,266* |
| Validation label files | 4,952* |

\*Label-file counts come from the project owner's dataset record and were not recalculated during reorganization.

Datasets are ignored by Git. Place COCO under `datasets/coco` and COCO128 under `datasets/coco128`. Run all commands from the repository root; `configs/coco_local.yaml` resolves its portable `path: coco` through Ultralytics.

```bash
python training/dataset_check.py --data coco128.yaml
python training/dataset_check.py --data configs/coco_local.yaml
python scripts/visualize_labels.py
```

Automatic dataset download is disabled in the inspection scripts.

![Ground-truth annotation sample](assets/annotation_sample.jpg)

## 6. Model Training

The current fine-tuning run used 10% of COCO training data, batch 8, 640-pixel inputs, AdamW with initial learning rate 5e-5, seed 42, AMP, and a maximum of 30 epochs. Eleven epochs are present in `results.csv`; the best checkpoint is epoch 1.

Example reproduction command, using a new output name:

```bash
python -m training.train --model weights/yolo26n.pt --data configs/coco_local.yaml --run-dir runs/finetune_reproduction --fraction 0.1 --epochs 30 --patience 10 --batch 8 --imgsz 640 --device 0 --workers 0 --optimizer AdamW --lr0 0.00005 --weight-decay 0.0005 --warmup-epochs 1 --close-mosaic 5 --seed 42 --save-period 5 --dry-run
```

Only this dry-run was executed; training was not started. Remove `--dry-run` only when a new training run is intended. The wrapper refuses an existing run directory. See [docs/training.md](docs/training.md) for experiment configurations and unified PT/ONNX evaluation commands.

![Fine-tuning curves](assets/results/exp03_coco_finetune_training_curves.png)

## 7. Model Evaluation

All four models were evaluated on COCO val2017 with `training/evaluate.py`, 640-pixel inputs, and Ultralytics 8.4.231:

| Model | Batch/device | mAP50 | mAP50-95 | AP75 | Report |
|---|---|---:|---:|---:|---|
| Baseline PT | 8 / RTX 4060 | 0.568576 | 0.408037 | 0.443122 | `runs/unified_evaluation/baseline_pt_complete.json` |
| Fine-tuned PT | 8 / RTX 4060 | 0.558596 | 0.398544 | 0.433197 | `runs/unified_evaluation/finetune_pt_complete.json` |
| Baseline ONNX | 1 / CPU | 0.558169 | 0.402782 | 0.436473 | `runs/unified_evaluation/baseline_onnx.json` |
| Fine-tuned ONNX | 1 / CPU | 0.546313 | 0.389176 | 0.421563 | `runs/unified_evaluation/finetune_onnx.json` |

Fine-tuned PT is 0.00949 lower in mAP50-95 and 0.00998 lower in mAP50 than baseline PT. It is **not an accuracy improvement**. Baseline ONNX is 0.00525 below baseline PT in mAP50-95; fine-tuned ONNX is 0.00937 below fine-tuned PT. These backend differences require further investigation and are not hidden behind export flags. See [docs/UNIFIED_EVALUATION.md](docs/UNIFIED_EVALUATION.md) for area AP, provenance, and analysis.

## 8. ONNX Export

Both ONNX models pass `onnx.checker` and share the following contract:

| Property | Value |
|---|---|
| Opset | 17 |
| Input | `[1, 3, 640, 640]`, float32 |
| Output | `[1, 1000, 6]`, float32 |
| Columns | `x1, y1, x2, y2, confidence, class_id` |
| End-to-end head | `end2end=True` |

Use the safe wrapper to export a copied PT into a new output path. Existing ONNX and manifest files are rejected:

```bash
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17 --dry-run
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17
```

A real safe export and overwrite-refusal test passed. See [docs/export.md](docs/export.md) for validation details.

## 9. ONNX Inference

```bash
python inference/onnx_detector.py --model deployment/models/yolo26n_baseline.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_baseline_result.jpg
python inference/onnx_detector.py --model deployment/models/yolo26n_coco_finetune.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_finetune_result.jpg
```

The implementation uses `CPUExecutionProvider`. Because the exported graph is end-to-end, Python does not apply a second NMS operation.

| Baseline result | Fine-tuned result |
|---|---|
| ![Baseline ONNX inference](assets/results/baseline_result.jpg) | ![Fine-tuned ONNX inference](assets/results/finetune_result.jpg) |

Run the lightweight tests:

```bash
python -m unittest discover -s tests -v
```

The ONNX tests skip cleanly when local model files are unavailable.

## 10. TensorRT Deployment

**Validated on Jetson for FP32/FP16 inference and benchmark; FP16 accuracy comparison is still pending.** `export/build_engine.py` builds FP32 with `--noTF32` and FP16 with `--fp16`, refusing existing engine files. `inference/tensorrt_detector.py` implements fixed-shape FP32/FP16 IO, CUDA copies, asynchronous execution, postprocessing, timing, and resource cleanup.

```bash
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp32.engine
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp16.engine --fp16
```

Run these commands on Jetson. CUDA and TensorRT remain JetPack system components. See [docs/deployment.md](docs/deployment.md).

## 11. Jetson Deployment

**Validated with physical-camera display and headless runs.** `deployment/jetson/camera_demo.py` provides latest-frame capture, dropped-frame counts, detection drawing, end-to-end FPS, headless mode, and cleanup. Remote GUI streaming is optional and not required for local deployment.

```bash
python -m deployment.jetson.camera_demo --engine deployment/engines/yolo26n_fp32.engine --classes configs/coco_local.yaml --source 0 --max-frames 1000 --output runs/camera/fp32_summary.json
```

PT, ONNX, and TensorRT engines are excluded from Git and should be distributed separately with SHA256 checksums after license review. Follow [docs/JETSON_WORKFLOW.md](docs/JETSON_WORKFLOW.md) for the complete Jetson procedure, [docs/STABILITY.md](docs/STABILITY.md) for FP32/FP16 consistency and long-running checks, and [docs/MODEL_RELEASE.md](docs/MODEL_RELEASE.md) for proposed release assets.

## 12. FastAPI Backend

**Optional remote interface; local hardware streaming NOT TESTED.** The service exposes `GET /health`, `GET /api/status`, `POST /api/start`, `POST /api/stop`, `PATCH /api/config`, and `WS /ws/detections`. REST, WebSocket JPEG streaming, and real Uvicorn health/status requests were tested with a fake detector/camera.

```bash
python -m pip install -r requirements/backend.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The start endpoint expects a Jetson engine and camera. Use `--host 0.0.0.0` only in a controlled network with appropriate access control.

## 13. PyQt6 GUI

**Implemented; live stream NOT TESTED.** The PyQt6 client displays JPEG frames, detection counts, frame IDs, and timing, with service start/stop controls and a WebSocket worker thread.

```bash
python -m pip install -r requirements/frontend.txt -r requirements/ci.txt
python -m frontend.main
```

The window and service-control calls passed an offscreen Qt test. Qt reported only a missing font-directory warning in the isolated test environment.

## 14. Performance Benchmark

A repeated-single-image ONNX Runtime CPU benchmark has been executed with 20 warm-up and 100 measured iterations on `assets/demo/bus.jpg`:

| Model | Mean total ms | P95 ms | Throughput FPS |
|---|---:|---:|---:|
| Baseline ONNX | 18.720 | 21.087 | 53.42 |
| Fine-tuned ONNX | 19.313 | 22.217 | 51.78 |
| Jetson TensorRT FP32 | 35.808 | 38.081 | 27.93 |
| Jetson TensorRT FP16 | 22.470 | 23.334 | 44.50 |

These are repeated-single-image microbenchmark results on their respective platforms, not camera FPS. Jetson FP16 is approximately 1.59× faster than FP32 by mean total latency under the same benchmark configuration. A physical-camera run processed 1,000 frames with zero drops and 5.005 FPS with OpenCV display enabled. Headless mode measured 4.980 FPS over 391 frames, showing capture-limited throughput. FP16 accuracy, live FastAPI/PyQt6 streaming, memory, thermal, and power remain NOT TESTED. Commands and raw report paths are in [docs/benchmark.md](docs/benchmark.md).

## 15. Project Structure

```text
YOLO26-EdgeVision/
├── assets/
│   ├── demo/                 # Sample input image
│   └── results/              # Selected inference and experiment images
├── backend/
│   ├── main.py               # FastAPI REST and WebSocket app
│   └── services/detection_service.py
├── benchmarks/               # ONNX/TensorRT microbenchmarks
├── configs/coco_local.yaml
├── datasets/                 # Local only; ignored
├── deployment/
│   ├── jetson/camera_demo.py
│   └── models/               # Local only; ignored model artifacts
├── docs/                     # Audit and technical documentation
├── export/
│   ├── export_onnx.py        # Safe ONNX export
│   └── build_engine.py       # FP32/FP16 TensorRT build wrapper
├── frontend/
│   ├── main.py               # PyQt6 client
│   └── protocol.py
├── inference/
│   ├── base_detector.py
│   ├── onnx_detector.py
│   ├── tensorrt_detector.py
│   ├── preprocess.py
│   └── postprocess.py
├── requirements/
│   ├── app.txt
│   ├── backend.txt
│   ├── ci.txt
│   ├── frontend.txt
│   ├── windows.txt
│   └── jetson.txt
├── runs/                     # Local only; ignored experiment evidence
├── scripts/visualize_labels.py
├── tests/                    # Unit and integration tests
├── training/
│   ├── dataset_check.py
│   ├── evaluate.py
│   └── train.py
├── weights/                  # Local only; ignored
├── .env.example
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── README_CN.md
└── requirements.txt
```

## 16. Installation

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements/windows.txt
```

`requirements/windows.txt` pins the verified direct dependencies and uses the PyTorch CUDA 12.6 package index. It does not upgrade an existing environment unless you explicitly run the installation command.

For Jetson, review [docs/deployment.md](docs/deployment.md) and `requirements/jetson.txt` on the device. That file is not a tested lockfile.

## 17. Quick Start

1. Install the Windows dependencies.
2. Keep or download the model artifacts at `deployment/models/`; they are not included in Git.
3. Run the ONNX inference command in Section 9.
4. Run `python -m unittest discover -s tests -v`.
5. Inspect `runs/onnx_baseline_result.jpg` and `runs/onnx_finetune_result.jpg`.

Dataset-dependent commands additionally require the local COCO directories described in Section 5. `.env.example` documents non-secret local configuration examples; the current ONNX CLI uses command-line arguments directly.

## 18. Roadmap

1. Investigate the measured PT/ONNX metric gap and preserve area-AP summaries in future evaluations.
2. Validate FP16 detection consistency and accuracy against FP32 on fixed images and a labeled evaluation set.
3. Run physical-camera, disconnect/reconnection, and long-running stability tests.
4. Validate FastAPI/PyQt6 against the real Jetson stream and record end-to-end FPS.
5. Keep lightweight CI and clean-clone application tests passing; GitHub Actions execution is NOT TESTED until the workflow is pushed.
6. Publish model releases with hashes, provenance, and appropriate license notices.

## 19. License

The repository source code is licensed under the [MIT License](LICENSE).

Third-party frameworks and model artifacts retain their own licenses. The current Ultralytics package and ONNX metadata identify **AGPL-3.0** terms; review those terms when distributing models or combined applications. PyQt6 licensing will also be reviewed before distributing the GUI. Dataset and sample-image redistribution remains subject to their respective sources and licenses.

## 20. Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO26 tooling and pretrained weights.
- [COCO](https://cocodataset.org/) for the detection dataset.
- [ONNX](https://onnx.ai/) and [ONNX Runtime](https://onnxruntime.ai/) for portable model execution.
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) and Jetson for the edge runtime.
- [FastAPI](https://fastapi.tiangolo.com/) and [PyQt](https://www.riverbankcomputing.com/software/pyqt/) for the service and desktop client.
