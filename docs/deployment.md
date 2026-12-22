# Jetson and TensorRT Deployment

## Status

**Planned / NOT TESTED.** No TensorRT engine, TensorRT Python detector, Jetson camera stream, FastAPI service, or PyQt6 client is implemented in the current repository.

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

## Planned engine builds

Run engine builds on the Jetson itself. Engines are device and TensorRT-version specific.

```bash
mkdir -p deployment/engines
/usr/src/tensorrt/bin/trtexec --onnx=deployment/models/yolo26n_coco_finetune.onnx --saveEngine=deployment/engines/yolo26n_fp32.engine --noTF32
/usr/src/tensorrt/bin/trtexec --onnx=deployment/models/yolo26n_coco_finetune.onnx --saveEngine=deployment/engines/yolo26n_fp16.engine --fp16
```

The fixed-shape ONNX should be used for the first implementation. Record TensorRT logs, IO tensors, dtypes, and actual output signatures. FP16 flags do not imply that every IO tensor becomes FP16.

## Future service architecture

The intended implementation order is:

1. Load and validate one engine on Jetson.
2. Match the current `ONNXDetector` preprocessing and detection contract.
3. Compare FP32 and FP16 accuracy and latency under controlled conditions.
4. Add a single-owner capture/inference worker with a latest-frame queue.
5. Expose health, status, start/stop, configuration, and detection-stream APIs through FastAPI.
6. Connect a PyQt6 client using worker threads for network and image decoding.
7. Run camera, disconnect/reconnect, long-running stability, and end-to-end FPS tests.

Until those steps finish, no Jetson real-time deployment or FPS claim is made.
