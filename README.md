# YOLO26-EdgeVision

[中文文档](README_CN.md)

A traceable YOLO26n computer vision project covering COCO training records, ONNX export, ONNX Runtime inference, and a planned NVIDIA Jetson edge-deployment pipeline.

## 1. Project Introduction

YOLO26-EdgeVision documents the path from an official YOLO26n detector to a fine-tuned COCO 2017 model and a standalone ONNX Runtime application. The repository preserves experiment evidence and separates implemented functionality from the planned TensorRT, FastAPI, PyQt6, and camera-streaming work.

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
| Controlled PT/ONNX accuracy comparison | In Progress; artifacts exist, summaries are incomplete |
| TensorRT FP32/FP16 | Planned / NOT TESTED |
| Jetson camera deployment | Planned / NOT TESTED |
| FastAPI backend | Planned |
| PyQt6 GUI | Planned |
| Formal FPS/latency benchmark | Planned / NOT TESTED |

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

### Planned edge system

```mermaid
flowchart LR
    A[Jetson camera] --> B[Capture and TensorRT worker]
    B --> C[FastAPI service]
    C --> D[PyQt6 desktop client]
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

Target Jetson environment reported by the project owner: AGX Orin Developer Kit, JetPack 6.2.1, Jetson Linux R36.4.7, Python 3.10.12, CUDA 12.6, TensorRT 10.3.0. **Jetson versions and execution were not tested from this workstation.**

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
yolo detect train model=weights/yolo26n.pt data=configs/coco_local.yaml fraction=0.1 epochs=30 patience=10 batch=8 imgsz=640 device=0 workers=0 optimizer=AdamW lr0=0.00005 weight_decay=0.0005 warmup_epochs=1 close_mosaic=5 seed=42 deterministic=True save_period=5 project=runs name=finetune_reproduction
```

This command is provided for reproducibility and was not run during repository reorganization. See [docs/training.md](docs/training.md) for all experiment configurations and validation commands.

![Fine-tuning curves](assets/results/exp03_coco_finetune_training_curves.png)

## 7. Model Evaluation

| Model | Validation data | mAP50 | mAP50-95 | AP75 | Evidence |
|---|---|---:|---:|---:|---|
| Official YOLO26n baseline | User record: COCO val2017 | 0.569 | 0.408 | 0.443 | User record and `runs/exp00_baseline/` artifacts |
| COCO fine-tuned, best epoch 1 | COCO val2017 | 0.55832 | 0.39825 | 0.433* | `runs/exp03_coco_finetune-2/results.csv`; *AP75 from user record |

The baseline record also reports AP small 0.212, AP medium 0.449, and AP large 0.589. mAP50-95 averages AP over IoU thresholds from 0.50 to 0.95 in steps of 0.05; mAP50 uses IoU 0.50.

The fine-tuned model is approximately 0.010 lower in mAP50-95 and also lower in mAP50. It is **not presented as an accuracy improvement**. The baseline directory does not preserve its original evaluation arguments, so a future controlled comparison should regenerate complete summaries under identical settings.

## 8. ONNX Export

Both ONNX models pass `onnx.checker` and share the following contract:

| Property | Value |
|---|---|
| Opset | 17 |
| Input | `[1, 3, 640, 640]`, float32 |
| Output | `[1, 1000, 6]`, float32 |
| Columns | `x1, y1, x2, y2, confidence, class_id` |
| End-to-end head | `end2end=True` |

To avoid overwriting verified artifacts, copy a candidate PT into `export/artifacts` and export that copy. See [docs/export.md](docs/export.md) for the safe PowerShell workflow and validation commands.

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

**Planned / NOT TESTED.** No engine or TensorRT detector is included. The intended first step is to build FP32 and FP16 engines on the Jetson from the fixed-shape ONNX, then validate IO and accuracy before measuring performance. CUDA and TensorRT remain JetPack system components rather than generic pip dependencies.

See [docs/deployment.md](docs/deployment.md) for proposed `trtexec` commands.

## 11. Jetson Deployment

**Planned / NOT TESTED.** Model transfer, on-device engine construction, camera capture, and real-time detection have not been verified. PT, ONNX, and TensorRT engines are excluded from Git and should be distributed separately with SHA256 checksums after license review.

## 12. FastAPI Backend

**Planned.** The proposed service will expose health/status, start/stop, runtime configuration, and a detection stream. A single capture/inference worker and latest-frame queue are planned to avoid unbounded latency. There is currently no `backend` application to run.

## 13. PyQt6 GUI

**Planned.** The proposed desktop client will display video, boxes, class names, confidence, FPS, and timing while network and decoding work runs outside the GUI thread. There is currently no `frontend` application to run.

## 14. Performance Benchmark

No controlled FPS, latency, speedup, memory, thermal, or power results are available. Single-image smoke-test timings are not presented as benchmarks.

Future reports will separate preprocessing, inference, postprocessing, transfer, encoding, and display costs, with warm-up, repeated measurements, P50/P95 latency, and end-to-end FPS. See [docs/benchmark.md](docs/benchmark.md).

## 15. Project Structure

```text
YOLO26-EdgeVision/
├── assets/
│   ├── demo/                 # Sample input image
│   └── results/              # Selected inference and experiment images
├── backend/                  # Planned FastAPI service
├── benchmarks/               # Planned benchmark tooling
├── configs/coco_local.yaml
├── datasets/                 # Local only; ignored
├── deployment/models/        # Local only; ignored model artifacts
├── docs/                     # Audit and technical documentation
├── export/                   # Planned export tooling / ignored working artifacts
├── frontend/                 # Planned PyQt6 client
├── inference/onnx_detector.py
├── requirements/
│   ├── windows.txt
│   └── jetson.txt
├── runs/                     # Local only; ignored experiment evidence
├── scripts/visualize_labels.py
├── tests/
│   ├── test_onnx.py
│   ├── test_postprocess.py
│   └── test_preprocess.py
├── training/dataset_check.py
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
py -3.11 -m venv .venv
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

1. Reproduce baseline and fine-tuned evaluations with complete configuration and per-class summaries.
2. Add safe, reproducible training/export command wrappers without overwriting artifacts.
3. Build and validate TensorRT FP32 on Jetson, then evaluate FP16.
4. Implement controlled ONNX/TensorRT accuracy and latency benchmarks.
5. Implement Jetson camera capture and the unified detector interface.
6. Add FastAPI streaming and then the PyQt6 desktop client.
7. Run disconnect, reconnection, long-running stability, and end-to-end camera tests.
8. Publish model releases with hashes, provenance, and appropriate license notices.

## 19. License

The repository source code is licensed under the [MIT License](LICENSE).

Third-party frameworks and model artifacts retain their own licenses. The current Ultralytics package and ONNX metadata identify **AGPL-3.0** terms; review those terms when distributing models or combined applications. PyQt6 licensing will also be reviewed before distributing the planned GUI. Dataset and sample-image redistribution remains subject to their respective sources and licenses.

## 20. Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO26 tooling and pretrained weights.
- [COCO](https://cocodataset.org/) for the detection dataset.
- [ONNX](https://onnx.ai/) and [ONNX Runtime](https://onnxruntime.ai/) for portable model execution.
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) and Jetson for the planned edge runtime.
- [FastAPI](https://fastapi.tiangolo.com/) and [PyQt](https://www.riverbankcomputing.com/software/pyqt/) for the planned service and desktop client.
