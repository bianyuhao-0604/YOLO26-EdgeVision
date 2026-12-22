# YOLO26-EdgeVision

[English README](README.md)

一个强调实验可追溯性的 YOLO26n 计算机视觉项目，涵盖 COCO 训练记录、ONNX 导出、ONNX Runtime 推理，以及规划中的 NVIDIA Jetson 边缘部署链路。

## 1. 项目介绍

YOLO26-EdgeVision 记录了从官方 YOLO26n 检测模型、COCO 2017 微调模型到独立 ONNX Runtime 应用的工程流程。仓库保留实验证据，并明确区分已实现功能与规划中的 TensorRT、FastAPI、PyQt6 和摄像头视频流功能。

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
| 受控 PT/ONNX 精度对比 | 进行中；已有产物，摘要不足 |
| TensorRT FP32/FP16 | Planned / NOT TESTED |
| Jetson 摄像头部署 | Planned / NOT TESTED |
| FastAPI 后端 | Planned |
| PyQt6 GUI | Planned |
| 正式 FPS/延迟基准 | Planned / NOT TESTED |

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

### 规划中的边缘系统

```mermaid
flowchart LR
    A[Jetson 摄像头] --> B[采集与 TensorRT 工作线程]
    B --> C[FastAPI 服务]
    C --> D[PyQt6 桌面客户端]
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

项目所有者提供的 Jetson 目标环境：AGX Orin Developer Kit、JetPack 6.2.1、Jetson Linux R36.4.7、Python 3.10.12、CUDA 12.6、TensorRT 10.3.0。**本工作站无法独立验证 Jetson 版本或运行情况。**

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
yolo detect train model=weights/yolo26n.pt data=configs/coco_local.yaml fraction=0.1 epochs=30 patience=10 batch=8 imgsz=640 device=0 workers=0 optimizer=AdamW lr0=0.00005 weight_decay=0.0005 warmup_epochs=1 close_mosaic=5 seed=42 deterministic=True save_period=5 project=runs name=finetune_reproduction
```

该命令仅用于记录复现方法，本次整理没有执行。完整实验配置和验证命令见 [docs/training.md](docs/training.md)。

![微调训练曲线](assets/results/exp03_coco_finetune_training_curves.png)

## 7. 模型评估

| 模型 | 验证数据 | mAP50 | mAP50-95 | AP75 | 结果来源 |
|---|---|---:|---:|---:|---|
| 官方 YOLO26n 基线 | 用户记录：COCO val2017 | 0.569 | 0.408 | 0.443 | 用户记录与 `runs/exp00_baseline/` 产物 |
| COCO 微调，最佳第 1 轮 | COCO val2017 | 0.55832 | 0.39825 | 0.433* | `runs/exp03_coco_finetune-2/results.csv`；*AP75 来自用户记录 |

基线历史记录还包括 AP small 0.212、AP medium 0.449、AP large 0.589。mAP50-95 表示 IoU 从 0.50 到 0.95、步长 0.05 的平均 AP；mAP50 使用 IoU 0.50。

微调模型的 mAP50-95 下降约 0.010，mAP50 也下降，**不能宣传为微调提升了性能**。基线目录未保存原始评估参数，后续仍需在完全一致配置下重新生成完整摘要。

## 8. ONNX 导出

两个 ONNX 均通过 `onnx.checker`，接口如下：

| 属性 | 值 |
|---|---|
| Opset | 17 |
| 输入 | `[1, 3, 640, 640]`，float32 |
| 输出 | `[1, 1000, 6]`，float32 |
| 输出列 | `x1, y1, x2, y2, confidence, class_id` |
| 端到端输出头 | `end2end=True` |

为避免覆盖已验证模型，应先把候选 PT 复制到 `export/artifacts` 再导出。安全 PowerShell 流程和验证命令见 [docs/export.md](docs/export.md)。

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

**Planned / NOT TESTED。** 当前没有 Engine 或 TensorRT 检测器。计划先在 Jetson 上从固定形状 ONNX 构建 FP32 和 FP16 Engine，验证输入输出与精度后再测试性能。CUDA 和 TensorRT 使用 JetPack 系统组件，不写成普通 pip 依赖。

拟使用的 `trtexec` 命令见 [docs/deployment.md](docs/deployment.md)。

## 11. Jetson 部署

**Planned / NOT TESTED。** 模型传输、设备端 Engine 构建、摄像头采集和实时检测均未验证。PT、ONNX、TensorRT Engine 不进入 Git，应在许可审查后通过独立发布或安全传输分发，并附 SHA256。

## 12. FastAPI 后端

**Planned。** 计划提供健康状态、运行状态、启停、运行配置和检测结果流接口，并使用单一采集/推理工作线程及最新帧队列控制延迟。当前没有可运行的 `backend` 应用。

## 13. PyQt6 GUI

**Planned。** 计划显示视频、检测框、类别、置信度、FPS 和耗时，网络与解码工作在 GUI 线程之外执行。当前没有可运行的 `frontend` 应用。

## 14. 性能基准

目前没有受控 FPS、延迟、加速比、内存、温度或功耗结果。单图冒烟测试耗时不作为正式基准。

后续将分别记录预处理、推理、后处理、设备传输、编码和显示耗时，并包含预热、重复测量、P50/P95 延迟及端到端 FPS。详见 [docs/benchmark.md](docs/benchmark.md)。

## 15. 项目结构

```text
YOLO26-EdgeVision/
├── assets/
│   ├── demo/                 # 示例输入图片
│   └── results/              # 精选推理与实验图片
├── backend/                  # 规划中的 FastAPI 服务
├── benchmarks/               # 规划中的性能测试工具
├── configs/coco_local.yaml
├── datasets/                 # 仅本地保留，Git 忽略
├── deployment/models/        # 仅本地保留，模型被 Git 忽略
├── docs/                     # 审查与技术文档
├── export/                   # 规划中的导出工具及本地工作产物
├── frontend/                 # 规划中的 PyQt6 客户端
├── inference/onnx_detector.py
├── requirements/
│   ├── windows.txt
│   └── jetson.txt
├── runs/                     # 仅本地保留，实验产物被 Git 忽略
├── scripts/visualize_labels.py
├── tests/
│   ├── test_onnx.py
│   ├── test_postprocess.py
│   └── test_preprocess.py
├── training/dataset_check.py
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
py -3.11 -m venv .venv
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

1. 在完整配置下复现基线和微调评估，补充逐类别摘要。
2. 添加安全、可复现且不会覆盖原模型的训练/导出命令封装。
3. 在 Jetson 构建并验证 TensorRT FP32，再评估 FP16。
4. 实现受控 ONNX/TensorRT 精度和延迟基准。
5. 实现 Jetson 摄像头采集和统一检测器接口。
6. 添加 FastAPI 视频流服务，再实现 PyQt6 桌面客户端。
7. 完成断连、重连、长时间稳定性和端到端摄像头测试。
8. 在许可审查后发布带哈希和来源信息的模型 Release。

## 19. 许可证

仓库源代码采用 [MIT License](LICENSE)。

第三方框架和模型文件保留各自许可证。当前 Ultralytics 包与 ONNX 元数据标识 **AGPL-3.0** 条款，分发模型或组合应用时应审查相应义务；规划中的 PyQt6 GUI 在分发前也需审查许可。数据集和示例图片的再分发遵循各自来源与许可。

## 20. 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics)：YOLO26 工具和预训练权重。
- [COCO](https://cocodataset.org/)：目标检测数据集。
- [ONNX](https://onnx.ai/) 与 [ONNX Runtime](https://onnxruntime.ai/)：可移植模型执行。
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) 与 Jetson：规划中的边缘运行环境。
- [FastAPI](https://fastapi.tiangolo.com/) 与 [PyQt](https://www.riverbankcomputing.com/software/pyqt/)：规划中的服务和桌面客户端。
