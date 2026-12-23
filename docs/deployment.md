# Jetson and TensorRT Deployment

## Status

TensorRT FP32 single-image inference, FP32/FP16 benchmarks, and physical-camera FP16 runs with display and headless mode are validated on Jetson. Camera throughput is capture-limited at approximately 5 FPS. FP16 accuracy comparison, FastAPI/PyQt6 live streaming, and long-running deployment remain NOT TESTED. FastAPI/PyQt6 validation is recorded separately in the development log.

User-provided target environment:

| Component | Version |
|---|---|
| Device | NVIDIA Jetson AGX Orin Developer Kit |
| JetPack | 6.2.1 |
| Jetson Linux | R36.4.7 |
| Python | 3.10.12 |
| CUDA | 12.6 |
| TensorRT | 10.3.0 |

These Jetson versions were not independently verified from this Windows workstation.

## Dependency boundary

CUDA and TensorRT belong to the JetPack system installation. Do not replace them with generic pip wheels built for another architecture. Use `/usr/bin/python3` when the TensorRT bindings are installed into the system Python. OpenCV is expected from the Jetson system packages. `requirements/jetson.txt` only lists Python packages needed by the current ONNX path and is not a tested deployment lockfile.

## Model transfer

PT, ONNX, and engine files are ignored by Git. After a license review, models can be transferred with SCP or published as separate GitHub Release assets with SHA256 files.

Example, after replacing the placeholder address:

```bash
scp deployment/models/yolo26n_coco_finetune.onnx user@JETSON_IP:~/YOLO26-EdgeVision/deployment/models/
```

## Engine builds

Run engine builds on the Jetson itself. Engines are device and TensorRT-version specific. Build FP32 first, then FP16. Both commands refuse an existing output file; dry-run was tested on Windows, actual `trtexec` execution was not.

```bash
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp32.engine --dry-run
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp32.engine
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp16.engine --fp16 --dry-run
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp16.engine --fp16
```

The fixed-shape ONNX should be used for the first implementation. Record TensorRT logs, IO tensors, dtypes, and actual output signatures. FP16 flags do not imply that every IO tensor becomes FP16.

## Camera demo

`deployment/jetson/camera_demo.py` implements a bounded latest-frame queue, dropped-frame statistics, inference, drawing, end-to-end FPS, optional headless execution, and resource cleanup. Unit tests use fake capture/detector objects; no physical camera test has been performed.

```bash
python -m deployment.jetson.camera_demo --engine deployment/engines/yolo26n_fp32.engine --classes configs/coco_local.yaml --source 0 --max-frames 1000 --output runs/camera/fp32_summary.json
```

Add `--headless` on a device without display output. Use a new summary path for every run. The summary explicitly reports zero frames as `NOT TESTED`; fake-camera test FPS is never included in project benchmarks.

## FastAPI and PyQt6

Install the optional application dependencies in an isolated environment:

```bash
python -m pip install -r requirements/app.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python -m frontend.main
```

Available routes: `GET /health`, `GET /api/status`, `POST /api/start`, `POST /api/stop`, `PATCH /api/config`, and `WS /ws/detections`. The WebSocket sends JPEG, frame ID, detections, and timing. The PyQt6 worker decodes frames, draws boxes and labels, and shows detection count, total latency, and FPS.

REST, WebSocket, fake-service, frontend-protocol, worker, and offscreen GUI tests passed. Real Uvicorn `/health` and `/api/status` requests also passed on port 54321. Ports 8765 and 8766 were occupied during verification and were not used. Qt emitted a missing font-directory warning in the isolated environment. No real Jetson stream, GUI camera session, disconnect/reconnect, or long-running stability test has been performed.

Remaining hardware work:

1. Load and validate one FP32 engine on Jetson.
2. Compare FP32 and FP16 accuracy and latency under controlled conditions.
3. Run the physical-camera demo and record real end-to-end results.
4. Validate FastAPI/PyQt6 against the real Jetson stream, including reconnect and long-running behavior.
