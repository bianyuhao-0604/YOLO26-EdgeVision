# Jetson Consistency and Stability Checks

These commands are prepared for the Jetson. FP16 accuracy comparison and long-running stability remain **NOT TESTED** until their real reports are collected.

## 1. Compare FP32 and FP16 detections

Use identical input images and confidence thresholds. The following command compares boxes, classes, confidence deltas, missing detections, extra detections, and IoU. It does not calculate COCO mAP.

```bash
cd ~/YOLO26-EdgeVision
source .venv-jetson/bin/activate
python -m benchmarks.compare_detections \
  --reference deployment/engines/baseline_fp32_verification.engine \
  --candidate deployment/engines/baseline_fp16_verification.engine \
  --classes configs/coco_local.yaml \
  --image assets/demo/bus.jpg \
  --output runs/jetson/fp32_fp16_bus_consistency.json
```

Add more `--image` arguments for a fixed evaluation set. For an accuracy claim, use labeled data and a full mAP evaluation rather than this consistency report.

## 2. Inspect camera capabilities

```bash
v4l2-ctl --device /dev/video0 --all
v4l2-ctl --device /dev/video0 --list-formats-ext
```

Try a supported resolution and frame rate:

```bash
python -m deployment.jetson.camera_demo \
  --engine deployment/engines/baseline_fp16_verification.engine \
  --classes configs/coco_local.yaml \
  --source 0 \
  --width 640 \
  --height 480 \
  --fps 30 \
  --max-read-failures 30 \
  --max-frames 1000 \
  --output runs/jetson/fp16_camera_640x480_30fps.json
```

The driver decides whether requested values are applied. Record actual capture results rather than assuming 30 FPS.

## 3. Run a two-hour stability check

Use a new output path:

```bash
test ! -e runs/jetson/fp16_stability_2h.json
python -m deployment.jetson.camera_demo \
  --engine deployment/engines/baseline_fp16_verification.engine \
  --classes configs/coco_local.yaml \
  --source 0 \
  --headless \
  --width 640 \
  --height 480 \
  --fps 30 \
  --max-read-failures 100 \
  --duration 7200 \
  --output runs/jetson/fp16_stability_2h.json
```

The report includes processed frames, dropped frames, cumulative read failures, stop reason, and timing. A temporary camera failure no longer stops the stream immediately; the configured consecutive-failure limit controls termination.

In another terminal, collect system telemetry with a new log file:

```bash
test ! -e runs/jetson/tegrastats_stability.log
tegrastats --interval 1000 --logfile runs/jetson/tegrastats_stability.log
```

Stop telemetry after the camera run. Review memory, GPU utilization, temperature, power, and throttling from the real log.

## 4. Acceptance checks

- The process exits normally and releases the camera and TensorRT resources.
- No continuous memory growth or repeated CUDA/TensorRT errors.
- Read failures and stop reasons are documented.
- FP32/FP16 consistency is measured on more than one scene.
- Full FP16 accuracy is evaluated on labeled data before making an accuracy-equivalence claim.
