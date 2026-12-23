# Jetson 实机工作流

本手册与 Windows 的完整 COCO 评估并行使用。按 FP32 → FP16 → Benchmark → 摄像头 → FastAPI/PyQt6 顺序执行。所有输出使用新文件名，已有模型和 Engine 不覆盖。

当前验证状态：以下 Jetson 实机步骤均为 **NOT TESTED**，直到对应命令的真实输出被记录。不要在结果出来前填写 FPS、延迟或精度。

## 0. 前置条件

- Jetson AGX Orin，JetPack 6.2.1，TensorRT 10.3.0，Python 3.10.12。
- Jetson 与 Windows 可通过局域网连接。
- Windows 本地已有 `deployment/models/yolo26n_baseline.onnx`。
- 替换命令中的 `<JETSON_USER>` 和 `<JETSON_IP>`。
- 摄像头步骤需要实际相机；FastAPI/PyQt6 联调需要两台机器网络可达。

源码必须包含本轮文件：

```text
inference/tensorrt_detector.py
export/build_engine.py
deployment/jetson/camera_demo.py
backend/main.py
frontend/main.py
```

如果 Jetson 克隆的 GitHub 仓库没有这些文件，说明本轮源码尚未推送。先在 Windows 提交并推送，或使用安全方式复制源码后再继续。不要拿旧版仓库执行后续 Python 命令。

## 1. 获取源码并检查环境

在 Jetson 上执行：

```bash
cd ~
git clone https://github.com/bianyuhao-0604/YOLO26-EdgeVision.git
cd YOLO26-EdgeVision
test -f inference/tensorrt_detector.py
test -f export/build_engine.py
git log --oneline -3

python3 --version
dpkg -l | grep -E 'tensorrt|libnvinfer'
python3 - <<'PY'
import importlib.util
import sys
print('Python:', sys.version)
for name in ['tensorrt', 'cuda', 'cv2', 'numpy', 'onnxruntime']:
    print(name, 'FOUND' if importlib.util.find_spec(name) else 'MISSING')
try:
    import tensorrt as trt
    print('TensorRT:', trt.__version__)
except ImportError as error:
    print('TensorRT import failed:', error)
try:
    import cv2
    print('OpenCV:', cv2.__version__)
except ImportError as error:
    print('OpenCV import failed:', error)
PY
```

创建隔离环境，同时保留 JetPack 的系统 TensorRT 和 OpenCV：

```bash
cd ~/YOLO26-EdgeVision
/usr/bin/python3 -m venv --system-site-packages .venv-jetson
source .venv-jetson/bin/activate
python --version
python -m pip install -r requirements/jetson.txt
python -m pip install -r requirements/backend.txt
python -m pip check
python - <<'PY'
import tensorrt as trt
import cv2
from cuda.bindings import runtime
print('TensorRT:', trt.__version__)
print('OpenCV:', cv2.__version__)
print('CUDA Python runtime: OK')
PY
```

如果 `cuda.bindings` 不可用，检查 `python -c "from cuda import cudart; print(cudart)"`。两种导入方式均被当前检测器支持。不要用 Windows 的 PyTorch、CUDA 或 TensorRT wheel 覆盖 JetPack 组件。

## 2. 从 Windows 传输 ONNX

先在 Jetson 上创建目录并确认目标不存在：

```bash
mkdir -p ~/YOLO26-EdgeVision/deployment/models
cd ~/YOLO26-EdgeVision
test ! -e deployment/models/yolo26n_baseline_verification.onnx
```

在 **Windows Git Bash** 中执行：

```bash
scp /d/YOLO26-EdgeVision/deployment/models/yolo26n_baseline.onnx <JETSON_USER>@<JETSON_IP>:~/YOLO26-EdgeVision/deployment/models/yolo26n_baseline_verification.onnx
```

回到 Jetson 核对模型哈希：

```bash
cd ~/YOLO26-EdgeVision
sha256sum deployment/models/yolo26n_baseline_verification.onnx
```

预期 baseline ONNX SHA256：

```text
14ff453ea7bc17e68ebccc4112fb937b3adc57faa3c4e4e6bcb99ebcc6e232aa
```

## 3. 构建并验证 TensorRT FP32

```bash
cd ~/YOLO26-EdgeVision
source .venv-jetson/bin/activate
mkdir -p deployment/engines runs/jetson
python -m export.build_engine \
  --onnx deployment/models/yolo26n_baseline_verification.onnx \
  --output deployment/engines/baseline_fp32_verification.engine \
  --dry-run
python -m export.build_engine \
  --onnx deployment/models/yolo26n_baseline_verification.onnx \
  --output deployment/engines/baseline_fp32_verification.engine
```

第二次执行相同命令必须因文件已存在而停止，这是防覆盖行为。需要重建时使用新的 Engine 名称。

执行单图功能验证：

```bash
PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
import cv2
import numpy as np
from inference.tensorrt_detector import TensorRTDetector

detector = TensorRTDetector(
    'deployment/engines/baseline_fp32_verification.engine',
    'configs/coco_local.yaml',
)
try:
    image = cv2.imread('assets/demo/bus.jpg')
    detections, timing = detector.infer(image)
    assert image is not None
    assert all(np.isfinite(item['bbox']).all() for item in detections)
    print('Detections:', len(detections))
    print('First detections:', detections[:3])
    print('Timing:', timing)
finally:
    detector.close()
PY
```

保存真实控制台输出。此时尚不填写性能结论。

## 4. 运行 FP32 Benchmark 和摄像头

重复单图 Benchmark：

```bash
cd ~/YOLO26-EdgeVision
source .venv-jetson/bin/activate
python -m benchmarks.benchmark_tensorrt \
  --engine deployment/engines/baseline_fp32_verification.engine \
  --classes configs/coco_local.yaml \
  --image assets/demo/bus.jpg \
  --output runs/jetson/baseline_fp32_benchmark.json \
  --warmup 50 \
  --iterations 500
```

摄像头 Demo：

```bash
python -m deployment.jetson.camera_demo \
  --engine deployment/engines/baseline_fp32_verification.engine \
  --classes configs/coco_local.yaml \
  --source 0 \
  --max-frames 1000 \
  --output runs/jetson/baseline_fp32_camera.json
```

无显示器的 Jetson 使用：

```bash
python -m deployment.jetson.camera_demo \
  --engine deployment/engines/baseline_fp32_verification.engine \
  --classes configs/coco_local.yaml \
  --source 0 \
  --headless \
  --max-frames 1000 \
  --output runs/jetson/baseline_fp32_camera_headless.json
```

检查 `frames`、`captured_frames`、`dropped_frames`、`end_to_end_fps` 和 `last_timing`。零帧时保持 NOT TESTED，先排查 `/dev/video0` 和相机权限。

## 5. FP32 通过后构建 FP16

```bash
cd ~/YOLO26-EdgeVision
source .venv-jetson/bin/activate
python -m export.build_engine \
  --onnx deployment/models/yolo26n_baseline_verification.onnx \
  --output deployment/engines/baseline_fp16_verification.engine \
  --fp16 \
  --dry-run
python -m export.build_engine \
  --onnx deployment/models/yolo26n_baseline_verification.onnx \
  --output deployment/engines/baseline_fp16_verification.engine \
  --fp16
python -m benchmarks.benchmark_tensorrt \
  --engine deployment/engines/baseline_fp16_verification.engine \
  --classes configs/coco_local.yaml \
  --image assets/demo/bus.jpg \
  --output runs/jetson/baseline_fp16_benchmark.json \
  --warmup 50 \
  --iterations 500
```

重复第 4 节的单图检测和摄像头步骤，将输出名中的 `fp32` 改为 `fp16`。对比时保持模型、图片、相机、功耗模式和测量次数一致。FP16 精度需要在相同验证数据上另外评估，不能由 Engine 延迟推断。

## 6. 启动 FastAPI 并联调 Windows PyQt6

在 Jetson 上启动服务：

```bash
cd ~/YOLO26-EdgeVision
source .venv-jetson/bin/activate
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

在 Jetson 的另一个终端检查：

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/status
curl -X POST http://127.0.0.1:8000/api/start \
  -H 'Content-Type: application/json' \
  -d '{"engine":"deployment/engines/baseline_fp32_verification.engine","classes":"configs/coco_local.yaml","source":0,"confidence":0.25}'
curl http://127.0.0.1:8000/api/status
```

在 Windows 启动客户端：

```powershell
cd D:\YOLO26-EdgeVision
python -m pip install -r requirements/frontend.txt -r requirements/ci.txt
python -m frontend.main
```

在 GUI 中设置：

```text
API: http://<JETSON_IP>:8000
WebSocket: ws://<JETSON_IP>:8000/ws/detections
```

点击 `Start service` 和 `Connect`，检查视频、检测框、类别、置信度、检测数量、耗时和 FPS。完成后停止客户端，并在 Jetson 执行：

```bash
curl -X POST http://127.0.0.1:8000/api/stop
curl -X POST http://127.0.0.1:8000/api/config \
  -H 'Content-Type: application/json' \
  -d '{"confidence":0.4}'
```

服务绑定 `0.0.0.0` 只用于受控局域网测试。摄像头被其他进程占用时，先停止对应进程再启动服务。

## 7. 稳定性与结果回传

进行断连、重连、服务重启和长时间运行测试，记录实际时长、丢帧、错误日志、内存、温度和功耗。建议先运行 30–60 分钟，不预先承诺结果。

在 Windows Git Bash 中创建新的结果目录并回传 JSON：

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)
mkdir "/d/YOLO26-EdgeVision/runs/jetson_results/$RUN_ID"
scp <JETSON_USER>@<JETSON_IP>:~/YOLO26-EdgeVision/runs/jetson/*.json "/d/YOLO26-EdgeVision/runs/jetson_results/$RUN_ID/"
```

将真实结果更新到：

- `docs/benchmark.md`
- `docs/deployment.md`
- `docs/development_log.md`
- README / README_CN

不要把 Engine、数据集、完整实验输出或大型视频提交到 Git。模型 Releases 需要单独的许可审查、SHA256 和来源说明。
