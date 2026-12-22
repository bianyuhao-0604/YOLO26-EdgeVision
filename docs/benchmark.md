# Performance Benchmark

## Current status

There are no controlled benchmark results and no benchmark scripts in the repository. **FPS, latency, speedup, memory usage, and Jetson thermal/power results are NOT TESTED.**

A one-off ONNX Runtime call was used to verify functionality. Its timing is not reported as a benchmark because warm-up, repetition, input distribution, thread settings, and system load were not controlled.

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
| Windows | ONNX Runtime CPU | FP32 | Functional smoke test passed | No controlled result | Planned |
| Jetson AGX Orin | TensorRT | FP32 | NOT TESTED | NOT TESTED | Planned |
| Jetson AGX Orin | TensorRT | FP16 | NOT TESTED | NOT TESTED | Planned |
| Jetson + desktop | Camera/service/GUI | FP32/FP16 | NOT TESTED | NOT TESTED | Planned |

A future FP16 acceptance check should measure the actual accuracy difference rather than assume a fixed tolerance has been met.
