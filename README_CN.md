# YOLO26-EdgeVision

[English README](README.md)

一个强调实验可追溯性的 YOLO26n 计算机视觉项目，涵盖 COCO 评估、ONNX Runtime 推理，以及已在 NVIDIA Jetson AGX Orin 上验证的 TensorRT FP32/FP16 部署。

[![Tests](https://github.com/bianyuhao-0604/YOLO26-EdgeVision/actions/workflows/tests.yml/badge.svg)](https://github.com/bianyuhao-0604/YOLO26-EdgeVision/actions/workflows/tests.yml)

## 1. 项目介绍

YOLO26-EdgeVision 记录了从官方 YOLO26n 检测模型到 ONNX Runtime 推理及 Jetson TensorRT 摄像头部署的完整流程。FastAPI 和 PyQt6 作为可选远程接口组件，项目保留全部实验证据与实测结果。

当前微调实验的整体 COCO 精度有所下降，项目如实公开该结果，并将其作为后续受控实验的起点。

## 2. 项目特点

- 基线与微调 PT/ONNX 文件均具有来源记录和哈希对应关系。
- 固定形状端到端 ONNX，模型元数据包含 COCO 类别。
- 独立 OpenCV + ONNX Runtime 推理，包含 LetterBox、坐标还原、类别映射、置信度过滤、绘制和计时。
- 不依赖 COCO 全量数据的轻量单元测试与集成测试。
- 明确区分本地结果文件与用户提供的历史实验记录。
- Windows 与 Jetson 依赖分开说明，不导出整个虚拟环境。

| 功能 | 状态 |
|---|---|
| COCO128 训练冒烟测试 | 已完成 |
| COCO 子集训练实验 | 已完成 |
| 基线与微调 ONNX 导出 | 已完成 |
| ONNX Runtime 单图推理 | 已完成并测试 |
| 统一 PT/ONNX 评估 | 已完成 baseline/fine-tuned PT 与 ONNX 的 COCO val2017 评估 |
| 安全训练与 ONNX 导出封装 | 已实现；训练 dry-run 和真实安全导出已验证 |
| TensorRT FP32 | 已在 Jetson 验证单图推理和 500 次 Benchmark |
| TensorRT FP16 | 已完成 500 次 Jetson Benchmark；精度对比 NOT TESTED |
| Jetson 摄像头 Demo | 显示与 headless 物理摄像头测试均已验证；实时 GUI 视频流 NOT TESTED |
| FastAPI 后端 | 已实现；REST/WebSocket 使用伪服务验证，硬件 NOT TESTED |
| PyQt6 GUI | 已实现；离屏 Qt 测试通过，实时视频流 NOT TESTED |
| ONNX Runtime CPU 微基准 | 已完成 20 次预热 + 100 次测量 |
| TensorRT/Jetson 单图 FPS 与延迟基准 | 已完成 Jetson FP32 和 FP16 实测 |

## 3. 系统架构

### 已实现流程

```mermaid
flowchart LR
    A[COCO 2017] --> B[Ultralytics YOLO26n]
    B --> C[训练权重]
    C --> D[PT 部署模型]
    D --> E[端到端 ONNX]
    E --> F[ONNX Runtime CPU]
    F --> G[检测结果与可视化]
```

### Jetson 本地部署

```mermaid
flowchart LR
    A[Jetson 摄像头] --> B[采集工作线程]
    B --> C[TensorRT FP32/FP16]
    C --> D[OpenCV 显示或 headless 汇总]
    D -. 可选远程接口 .-> E[FastAPI 与 PyQt6]
```

推理接口约定和模块边界见 [docs/architecture.md](docs/architecture.md)。

## 4. 环境

已核实的 Windows 项目环境：

| 组件 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.11.6 |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| CUDA 构建 | 12.6 |
| Ultralytics | 8.4.231 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |

已验证的 Jetson 环境：AGX Orin Developer Kit、JetPack 6.2.1、Jetson Linux R36.4.7、Python 3.10.12、CUDA 12.6、TensorRT 10.3.0 和 cuda-python 12.6.x。项目所有者已完成 FP32/FP16 推理及物理摄像头验证。

## 5. 数据集

项目使用 COCO 2017，共 80 类：

| 项目 | 数量 |
|---|---:|
| 训练图片 | 118,287 |
| 验证图片 | 5,000 |
| 训练标签文件 | 117,266* |
| 验证标签文件 | 4,952* |

\*标签文件数量来自项目所有者记录，本次整理未重新逐个统计。

数据集已被 Git 忽略。本地目录应为 `datasets/coco` 和 `datasets/coco128`。所有命令从仓库根目录执行，`configs/coco_local.yaml` 中的可移植配置 `path: coco` 由 Ultralytics 解析。

```bash
python training/dataset_check.py --data coco128.yaml
python training/dataset_check.py --data configs/coco_local.yaml
python scripts/visualize_labels.py
```

检查脚本已禁用自动下载。

![真实标注样图](assets/annotation_sample.jpg)

## 6. 模型训练

当前微调使用 10% COCO 训练数据、batch 8、640 输入、AdamW、初始学习率 5e-5、seed 42 和 AMP，最多配置 30 epochs。`results.csv` 实际记录 11 轮，最佳权重来自第 1 轮。

使用新实验目录名的复现命令：

```bash
python -m training.train --model weights/yolo26n.pt --data configs/coco_local.yaml --run-dir runs/finetune_reproduction --fraction 0.1 --epochs 30 --patience 10 --batch 8 --imgsz 640 --device 0 --workers 0 --optimizer AdamW --lr0 0.00005 --weight-decay 0.0005 --warmup-epochs 1 --close-mosaic 5 --seed 42 --save-period 5 --dry-run
```

本次只执行了 dry-run，没有启动训练。只有准备开始新实验时才移除 `--dry-run`。封装会拒绝已有实验目录。实验配置和统一 PT/ONNX 评估命令见 [docs/training.md](docs/training.md)。

![微调训练曲线](assets/results/exp03_coco_finetune_training_curves.png)

## 7. 模型评估

已使用 `training/evaluate.py` 在 COCO val2017、640 输入和 Ultralytics 8.4.231 下完成四项评估：

| 模型 | 批次/设备 | mAP50 | mAP50-95 | AP75 | 报告 |
|---|---|---:|---:|---:|---|
| Baseline PT | 8 / RTX 4060 | 0.568576 | 0.408037 | 0.443122 | `runs/unified_evaluation/baseline_pt_complete.json` |
| Fine-tuned PT | 8 / RTX 4060 | 0.558596 | 0.398544 | 0.433197 | `runs/unified_evaluation/finetune_pt_complete.json` |
| Baseline ONNX | 1 / CPU | 0.558169 | 0.402782 | 0.436473 | `runs/unified_evaluation/baseline_onnx.json` |
| Fine-tuned ONNX | 1 / CPU | 0.546313 | 0.389176 | 0.421563 | `runs/unified_evaluation/finetune_onnx.json` |

Fine-tuned PT 相比 baseline PT 的 mAP50-95 下降 0.00949，mAP50 下降 0.00998，**微调没有带来精度提升**。Baseline ONNX 的 mAP50-95 比对应 PT 低 0.00525，fine-tuned ONNX 比对应 PT 低 0.00937。后端差异需要进一步分析，不能只用导出参数解释。面积 AP、来源和分析见 [docs/UNIFIED_EVALUATION.md](docs/UNIFIED_EVALUATION.md)。

## 8. ONNX 导出

两个 ONNX 均通过 `onnx.checker`，接口如下：

| 属性 | 值 |
|---|---|
| Opset | 17 |
| 输入 | `[1, 3, 640, 640]`，float32 |
| 输出 | `[1, 1000, 6]`，float32 |
| 输出列 | `x1, y1, x2, y2, confidence, class_id` |
| 端到端输出头 | `end2end=True` |

使用安全封装将 PT 副本导出到新路径，已有 ONNX 和清单文件会被拒绝：

```bash
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17 --dry-run
python -m export.export_onnx --model weights/yolo26n.pt --output runs/exports/candidate.onnx --imgsz 640 --batch 1 --opset 17
```

真实安全导出和拒绝覆盖测试均已通过，验证细节见 [docs/export.md](docs/export.md)。

## 9. ONNX 推理

```bash
python inference/onnx_detector.py --model deployment/models/yolo26n_baseline.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_baseline_result.jpg
python inference/onnx_detector.py --model deployment/models/yolo26n_coco_finetune.onnx --image assets/demo/bus.jpg --conf 0.25 --output runs/onnx_finetune_result.jpg
```

当前实现使用 `CPUExecutionProvider`。导出图已包含端到端检测头，因此 Python 不重复执行 NMS。

| 基线结果 | 微调结果 |
|---|---|
| ![基线 ONNX 推理](assets/results/baseline_result.jpg) | ![微调 ONNX 推理](assets/results/finetune_result.jpg) |

运行轻量测试：

```bash
python -m unittest discover -s tests -v
```

本地模型不存在时，ONNX 集成测试会明确跳过。

## 10. TensorRT 部署

**已在 Jetson 验证 FP32/FP16 推理和 Benchmark，FP16 精度对比仍待完成。** `export/build_engine.py` 使用 `--noTF32` 构建 FP32、使用 `--fp16` 构建 FP16，并拒绝已有 Engine。`inference/tensorrt_detector.py` 实现固定形状 FP32/FP16 IO、CUDA 拷贝、异步执行、后处理、计时和资源释放。

```bash
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp32.engine
python -m export.build_engine --onnx deployment/models/yolo26n_coco_finetune.onnx --output deployment/engines/yolo26n_fp16.engine --fp16
```

上述命令应在 Jetson 执行。CUDA 和 TensorRT 使用 JetPack 系统组件，详见 [docs/deployment.md](docs/deployment.md)。

## 11. Jetson 部署

**已通过物理摄像头显示和 headless 实测。** `deployment/jetson/camera_demo.py` 提供最新帧采集、丢帧统计、检测绘制、端到端 FPS、无界面模式及资源清理。远程 GUI 视频流为可选功能，本地部署不依赖它。

```bash
python -m deployment.jetson.camera_demo --engine deployment/engines/yolo26n_fp32.engine --classes configs/coco_local.yaml --source 0 --max-frames 1000 --output runs/camera/fp32_summary.json
```

PT、ONNX、TensorRT Engine 不进入 Git，应在许可审查后通过独立发布或安全传输分发，并附 SHA256。完整 Jetson 操作步骤见 [docs/JETSON_WORKFLOW.md](docs/JETSON_WORKFLOW.md)，一致性与稳定性检查见 [docs/STABILITY.md](docs/STABILITY.md)，拟发布模型见 [docs/MODEL_RELEASE.md](docs/MODEL_RELEASE.md)。

## 12. FastAPI 后端

**可选远程接口；本地硬件视频流 NOT TESTED。** 服务提供 `GET /health`、`GET /api/status`、`POST /api/start`、`POST /api/stop`、`PATCH /api/config` 和 `WS /ws/detections`。REST、WebSocket JPEG 视频帧及真实 Uvicorn 健康/状态请求已使用伪检测器和摄像头验证。

```bash
python -m pip install -r requirements/backend.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

启动接口需要 Jetson Engine 和摄像头。仅在受控网络中配置访问控制后使用 `--host 0.0.0.0`。

## 13. PyQt6 GUI

**已实现；实时视频流 NOT TESTED。** PyQt6 客户端显示 JPEG 视频帧、检测数量、帧 ID 和耗时，提供服务启停控制及 WebSocket 工作线程。

```bash
python -m pip install -r requirements/frontend.txt -r requirements/ci.txt
python -m frontend.main
```

窗口与服务控制调用已通过离屏 Qt 测试。独立验证环境中 Qt 仅报告缺少字体目录警告。

## 14. 性能基准

已在 `assets/demo/bus.jpg` 上完成 ONNX Runtime CPU 重复单图基准，包含 20 次预热和 100 次测量：

| 模型 | 平均总耗时 ms | P95 ms | 吞吐 FPS |
|---|---:|---:|---:|
| Baseline ONNX | 18.720 | 21.087 | 53.42 |
| Fine-tuned ONNX | 19.313 | 22.217 | 51.78 |
| Jetson TensorRT FP32 | 35.808 | 38.081 | 27.93 |
| Jetson TensorRT FP16 | 22.470 | 23.334 | 44.50 |

这些是各平台重复单图微基准结果，不代表摄像头 FPS。相同配置下，Jetson FP16 相比 FP32 约加速 1.59×。物理摄像头测试已处理 1,000 帧、无丢帧，启用 OpenCV 显示时端到端为 5.005 FPS。Headless 模式实测 391 帧、4.980 FPS，当前主要受采集帧率限制。FP16 精度、FastAPI/PyQt6 实时视频流、内存、温度和功耗仍为 NOT TESTED。命令和原始报告路径见 [docs/benchmark.md](docs/benchmark.md)。

## 15. 项目结构

```text
YOLO26-EdgeVision/
├── assets/
│   ├── demo/                 # 示例输入图片
│   └── results/              # 精选推理与实验图片
├── backend/
│   ├── main.py               # FastAPI REST 与 WebSocket 应用
│   └── services/detection_service.py
├── benchmarks/               # ONNX/TensorRT 微基准
├── configs/coco_local.yaml
├── datasets/                 # 仅本地保留，Git 忽略
├── deployment/
│   ├── jetson/camera_demo.py
│   └── models/               # 仅本地保留，模型被 Git 忽略
├── docs/                     # 审查与技术文档
├── export/
│   ├── export_onnx.py        # 安全 ONNX 导出
│   └── build_engine.py       # FP32/FP16 TensorRT 构建封装
├── frontend/
│   ├── main.py               # PyQt6 客户端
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
├── runs/                     # 仅本地保留，实验产物被 Git 忽略
├── scripts/visualize_labels.py
├── tests/                    # 单元与集成测试
├── training/
│   ├── dataset_check.py
│   ├── evaluate.py
│   └── train.py
├── weights/                  # 仅本地保留，Git 忽略
├── .env.example
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── README_CN.md
└── requirements.txt
```

## 16. 安装

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements/windows.txt
```

`requirements/windows.txt` 固定已核实的直接依赖，并使用 PyTorch CUDA 12.6 软件源。只有主动执行安装命令时才会改变现有环境。

Jetson 端应在设备上审查 [docs/deployment.md](docs/deployment.md) 和 `requirements/jetson.txt`，该文件不是经过实机验证的锁定依赖清单。

## 17. 快速开始

1. 安装 Windows 依赖。
2. 将模型保留或下载到 `deployment/models/`；模型不包含在 Git 仓库中。
3. 执行第 9 节的 ONNX 推理命令。
4. 执行 `python -m unittest discover -s tests -v`。
5. 查看 `runs/onnx_baseline_result.jpg` 和 `runs/onnx_finetune_result.jpg`。

数据集命令还需要第 5 节所述的本地 COCO 目录。`.env.example` 只提供无秘密的本地配置示例，当前 ONNX CLI 直接读取命令行参数。

## 18. 后续路线

1. 分析实测 PT/ONNX 指标差异，并在后续评估中保留面积 AP 摘要。
2. 在固定图片和带标注评估集上对比 FP16 与 FP32 的检测一致性和精度。
3. 完成物理摄像头、断连重连和长时间稳定性测试。
4. 使用真实 Jetson 视频流验证 FastAPI/PyQt6，并记录端到端 FPS。
5. 保持轻量 CI 和干净克隆应用测试通过；工作流推送前 GitHub Actions 执行状态为 NOT TESTED。
6. 在许可审查后发布带哈希和来源信息的模型 Release。

## 19. 许可证

仓库源代码采用 [MIT License](LICENSE)。

第三方框架和模型文件保留各自许可证。当前 Ultralytics 包与 ONNX 元数据标识 **AGPL-3.0** 条款，分发模型或组合应用时应审查相应义务；PyQt6 GUI 在分发前也需审查许可。数据集和示例图片的再分发遵循各自来源与许可。

## 20. 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics)：YOLO26 工具和预训练权重。
- [COCO](https://cocodataset.org/)：目标检测数据集。
- [ONNX](https://onnx.ai/) 与 [ONNX Runtime](https://onnxruntime.ai/)：可移植模型执行。
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) 与 Jetson：边缘运行环境。
- [FastAPI](https://fastapi.tiangolo.com/) 与 [PyQt](https://www.riverbankcomputing.com/software/pyqt/)：服务和桌面客户端。
