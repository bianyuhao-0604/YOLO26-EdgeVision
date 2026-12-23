# Performance Benchmark

## Current status

Repeated-single-image ONNX Runtime CPU benchmarks are implemented and executed locally. Jetson TensorRT FP32 and FP16 500-iteration benchmarks are validated. Physical-camera FP16 runs measured 5.005 FPS with display and 4.980 FPS headless, indicating capture-limited throughput. **FP16 accuracy comparison, FastAPI/PyQt6 live streaming, memory usage, thermal, and power results are NOT TESTED.**

The benchmark uses 20 warm-up iterations and 100 measured iterations on `assets/demo/bus.jpg`, ONNX Runtime 1.32.0 `CPUExecutionProvider`, Python 3.11.6, and an Intel Core i7-14700HX. FPS below means repeated-single-image throughput from mean total latency, not camera FPS.

| Model | Mean total ms | P50 ms | P95 ms | Mean inference ms | Throughput FPS | Report |
|---|---:|---:|---:|---:|---:|---|
| Baseline ONNX | 18.720 | 18.324 | 21.087 | 13.493 | 53.42 | `runs/verification/benchmarks/baseline_onnx_cpu.json` |
| Fine-tuned ONNX | 19.313 | 18.784 | 22.217 | 13.743 | 51.78 | `runs/verification/benchmarks/finetune_onnx_cpu.json` |
| Jetson TensorRT FP32 | 35.808 | 36.552 | 38.081 | 22.200 | 27.93 | `baseline_fp32_benchmark.json` (Jetson report) |
| Jetson TensorRT FP16 | 22.470 | 22.703 | 23.334 | 11.010 | 44.50 | `baseline_fp16_benchmark.json` (Jetson report) |

Jetson FP16 used the same 50 warm-up and 500 measured iterations, Python 3.10.12, and TensorRT 10.3.0. Engine SHA256 is `8f4f170b0f294451be2ffdd5030fcf3e327493c50cb0788abf1fabb32055d670`. Mean preprocessing/postprocessing were 10.805/0.655 ms. FP16 was approximately 1.59× faster than FP32 by mean total latency, and inference/transfer time was approximately 2.02× faster. FP16 accuracy has not been evaluated, so no accuracy-equivalence claim is made.

The physical-camera FP16 run captured and processed 1,000 frames in 199.798 seconds, with zero dropped frames and 5.005 end-to-end FPS with OpenCV display enabled. The last frame's preprocessing/inference/postprocessing/total times were 8.508/11.314/0.510/20.331 ms. This single-frame timing is not an average and is not presented as camera FPS.

The headless run processed 391 frames in 78.512 seconds with zero dropped frames and 4.980 FPS. It ended before the requested 1,000 frames when the read loop returned no packet. Display overhead is therefore not the main bottleneck; capture rate is the current limit. Detector throughput exceeds the camera input rate. The last headless frame's preprocessing/inference/postprocessing/total times were 16.258/11.037/0.854/28.149 ms.

Jetson FP32 used 50 warm-up and 500 measured iterations, Python 3.10.12, TensorRT 10.3.0, Linux tegra aarch64, and engine SHA256 `a26dc4174b0ad0cebf9f2ba58ed6c64dd619493706af39ee4c9afbc8850f1d73`. Mean preprocessing/postprocessing were 12.822/0.786 ms. FP32 single-image inference also returned five valid detections with bus confidence 0.92534542. Windows and Jetson timings come from different hardware and backends, so no speedup ratio is inferred.

Mean preprocessing/postprocessing were 5.013/0.214 ms for baseline and 5.350/0.220 ms for fine-tuned. These values are local microbenchmark results, not Jetson or end-to-end video claims. Reproduce with new output names:

```bash
python -m benchmarks.benchmark_onnx --model deployment/models/yolo26n_baseline.onnx --image assets/demo/bus.jpg --output runs/benchmarks/baseline_cpu.json --warmup 20 --iterations 100
python -m benchmarks.benchmark_onnx --model deployment/models/yolo26n_coco_finetune.onnx --image assets/demo/bus.jpg --output runs/benchmarks/finetune_cpu.json --warmup 20 --iterations 100
```

## Required measurement protocol

Future benchmarks should record:

- Device, power mode, operating system, Python, framework, CUDA/TensorRT versions.
- Model hash, input shape, output head, confidence threshold, and precision mode.
- Execution provider and thread/session configuration.
- Warm-up count, measured frame count, repetitions, and input source.
- Preprocessing, host-to-device copy, inference, device-to-host copy, postprocessing, encoding, and display timings where applicable.
- Mean, median, P95 latency, end-to-end FPS, and dropped-frame count.
- Accuracy on the same validation set for PT, ONNX, TensorRT FP32, and TensorRT FP16.

Asynchronous GPU execution must be synchronized before reading elapsed time. Engine-only latency and camera-to-GUI FPS must be reported separately.

## Planned comparison matrix

| Platform | Backend | Precision | Accuracy | Latency/FPS | Status |
|---|---|---|---|---|---|
| Windows RTX 4060 | PyTorch | FP32/AMP as configured | Existing validation records only | No controlled result | Planned |
| Windows | ONNX Runtime CPU | FP32 | COCO128 smoke evaluated | Repeated-single-image benchmark completed | Completed locally |
| Jetson AGX Orin | TensorRT | FP32 | NOT TESTED | NOT TESTED | Planned |
| Jetson AGX Orin | TensorRT | FP16 | NOT TESTED | NOT TESTED | Planned |
| Jetson + desktop | Camera/service/GUI | FP32/FP16 | NOT TESTED | NOT TESTED | Planned |

A future FP16 acceptance check should measure the actual accuracy difference rather than assume a fixed tolerance has been met.
