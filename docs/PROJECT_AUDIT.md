# YOLO26-EdgeVision 项目审查报告

## 1. 审查范围与保护约束

本报告记录工程化整理前的真实项目状态。审查覆盖源码、配置、模型、数据集、训练与评估产物、可视化、Git 状态和 Windows 依赖环境。

整理过程遵守以下约束：

- 不删除训练权重、ONNX、实验结果、数据集、缓存、视频或原始设计文档。
- 不重新下载 COCO，不重新训练或执行全量评估。
- 不覆盖已有模型和实验结果，不修改已验证的 ONNX 推理核心。
- 不安装、升级或更换 Python、PyTorch、CUDA、Ultralytics 版本。
- 不执行 Git 提交、推送、远程仓库修改或历史重写。

## 2. 原始目录结构

以下树形图省略数据集中的逐张图片/标签，以及各实验目录中重复命名的通用曲线和 batch 图片。

```text
YOLO26-EdgeVision/
├── .git/                         # 已初始化，无提交
├── assets/
│   └── annotation_sample.jpg
├── backend/                      # 空
├── benchmarks/                   # 空
├── configs/
│   └── coco_local.yaml
├── datasets/                     # 约 41 GB
│   ├── coco/
│   │   ├── annotations/
│   │   ├── images/
│   │   │   ├── train2017/
│   │   │   ├── val2017/
│   │   │   ├── val2017.zip
│   │   │   └── .train2017.zip.*.part
│   │   ├── labels/
│   │   │   ├── train2017/
│   │   │   ├── val2017/
│   │   │   ├── train2017.cache
│   │   │   └── val2017.cache
│   │   ├── train2017.txt
│   │   ├── val2017.txt
│   │   └── test-dev2017.txt
│   ├── coco128/
│   ├── annotations_trainval2017.zip
│   ├── coco2017labels-segments.zip
│   ├── coco2017labels.zip
│   ├── train2017.zip
│   └── val2017.zip
├── deployment/
│   └── models/
│       ├── yolo26n_baseline.pt
│       ├── yolo26n_baseline.onnx
│       ├── yolo26n_coco_finetune.pt
│       └── yolo26n_coco_finetune.onnx
├── docs/                         # 空
├── export/                       # 空
├── frontend/                     # 空
├── inference/
│   └── onnx_detector.py
├── runs/                         # 约 850 MB
│   ├── exp00_baseline/
│   ├── exp02_coco_pilot/
│   ├── exp03_coco_finetune/      # 只有 args.yaml
│   ├── exp03_coco_finetune-2/
│   └── detect/
│       ├── predict/              # bus.jpg
│       ├── predict-2/            # 1.avi
│       ├── predict-3/            # 0.avi
│       ├── predict-4/            # bus.jpg
│       └── runs/
│           ├── coco128_smoke/
│           ├── exp05_baseline_pt/
│           ├── exp05_baseline_onnx/
│           ├── exp05_baseline_onnx-2/
│           └── exp05_finetune_onnx/
├── scripts/
│   ├── check_dataset.py
│   └── visualize_labels.py
├── tests/                        # 空
├── training/                     # 空
├── weights/
│   └── yolo26n.pt
├── YOLO26-EdgeVision.docx
├── baseline_result.jpg
├── bus.jpg
└── finetune_result.jpg
```

实验目录中的典型文件包括 `args.yaml`、`results.csv`、`results.png`、`predictions.json`、混淆矩阵、PR/P/R/F1 曲线、训练/验证 batch 图片及 `weights/`。并非每个目录都包含全部文件。

## 3. 已有功能与文件依赖

| 文件 | 当前功能 | 依赖与输入 | 输出 |
|---|---|---|---|
| `inference/onnx_detector.py` | ONNX 加载、LetterBox、BGR→RGB、NCHW/float32 归一化、ORT 推理、端到端输出解析、置信度过滤、坐标映射、类别映射、绘制与分阶段计时 | `cv2`、`numpy`、`onnxruntime`；默认 `deployment/models/yolo26n_coco_finetune.onnx`；CLI 必须提供图片 | 默认 `onnx_result.jpg` |
| `scripts/check_dataset.py` | COCO128 图像/标签数量、缺失标签、非法框、类别分布检查 | Ultralytics `check_det_dataset("coco128.yaml")`；本地 `datasets/coco128` | 控制台报告 |
| `scripts/visualize_labels.py` | 固定随机种子选择 COCO128 图片并绘制真实标注 | `cv2`、Ultralytics、`datasets/coco128` | `assets/annotation_sample.jpg`，并打开 GUI 窗口 |
| `configs/coco_local.yaml` | COCO 80 类训练/验证配置 | 原始 `path` 为 `D:/YOLO26-EdgeVision/datasets/coco`；引用 `train2017.txt` 和 `val2017.txt` | 供 Ultralytics 训练/验证使用 |
| `YOLO26-EdgeVision.docx` | 原始项目设计与实施计划 | 独立文档 | 无代码依赖 |

依赖关系概览：

```text
COCO 2017 + configs/coco_local.yaml
              ↓
       Ultralytics training
              ↓
runs/exp03_coco_finetune-2/weights/best.pt
              ↓ 复制/部署
 deployment/models/yolo26n_coco_finetune.pt
              ↓ ONNX export
 deployment/models/yolo26n_coco_finetune.onnx
              ↓
    inference/onnx_detector.py
              ↓
 检测结果、计时、可视化图片
```

## 4. 模型文件与来源对应

| 文件 | 字节数 | 审查结果 |
|---|---:|---|
| `weights/yolo26n.pt` | 5,544,453 | 与 baseline PT 的 SHA256 相同 |
| `deployment/models/yolo26n_baseline.pt` | 5,544,453 | 官方基线权重的本地副本 |
| `deployment/models/yolo26n_baseline.onnx` | 9,941,878 | ONNX checker 通过 |
| `deployment/models/yolo26n_coco_finetune.pt` | 5,496,773 | 与 `exp03_coco_finetune-2/weights/best.pt` 的 SHA256 相同 |
| `deployment/models/yolo26n_coco_finetune.onnx` | 9,941,840 | ONNX checker 通过 |

两个 ONNX 的共同规格：

- Opset 17，固定输入 `[1, 3, 640, 640]`。
- 输出 `[1, 1000, 6]`，类型 `float32`。
- 元数据含 COCO 80 类、`end2end=True`、`stride=32`、导出版本 Ultralytics 8.4.231。
- 输出每行按 `x1, y1, x2, y2, confidence, class_id` 解析。
- 使用历史 Windows 环境和 `bus.jpg` 做真实 CPU 推理，两者均返回 5 个有效检测框，坐标和置信度均为有限值。

当前 Python 代码没有独立 NMS。由于 ONNX 元数据明确标记端到端导出，不能在未核实图结构的情况下按原始 YOLO 头输出再添加一次 NMS。

## 5. 数据集审查

| 项目 | 记录 | 来源 |
|---|---:|---|
| Train images | 118,287 | 本地 `train2017.txt` 行数核实 |
| Val images | 5,000 | 本地 `val2017.txt` 行数核实 |
| Train labels | 117,266 | 用户提供的实验记录；本次未逐文件重算 |
| Val labels | 4,952 | 用户提供的实验记录；本次未逐文件重算 |
| Classes | 80 | `configs/coco_local.yaml` 和 ONNX 元数据核实 |

数据目录同时存在原始 ZIP、已解压图片/标签、Ultralytics cache、一个 `.part` 文件和 `.DS_Store`。这些内容可能仍有恢复或审计价值，全部保留，只从 Git 跟踪范围排除。

## 6. 实验记录与指标边界

### 6.1 COCO128 冒烟实验

- 目录：`runs/detect/runs/coco128_smoke/`。
- 配置：1 epoch、batch 8、640、预训练权重、seed 42。
- 结果：mAP50 0.65039，mAP50-95 0.48428。
- 用途：验证训练链路。COCO128 规模小且训练/验证图片复用，不能与完整 COCO val2017 指标直接比较。

### 6.2 官方基线

- 模型：`weights/yolo26n.pt` / `deployment/models/yolo26n_baseline.pt`。
- 数据集：用户记录为 COCO val2017。
- 本地证据：`runs/exp00_baseline/predictions.json`、曲线和验证 batch 图片。
- 本地缺少 `args.yaml` 和指标摘要，因此下表数字来源为用户提供的实验记录，而非本次重新计算：

| 指标 | 数值 |
|---|---:|
| AP@[0.50:0.95] | 0.408 |
| AP@0.50 | 0.569 |
| AP@0.75 | 0.443 |
| AP small | 0.212 |
| AP medium | 0.449 |
| AP large | 0.589 |

### 6.3 COCO 试点训练

- 目录：`runs/exp02_coco_pilot/`。
- 配置：`coco.yaml`、训练 fraction 0.1、2 epochs、batch 8、640、optimizer auto、seed 42、AMP。
- 第 2 轮：mAP50 0.55114，mAP50-95 0.39137。
- 该实验与正式微调、官方基线应分别描述。

### 6.4 当前微调实验

- 目录：`runs/exp03_coco_finetune-2/`。
- 数据：`configs/coco_local.yaml`，训练 fraction 0.1；验证为 val2017。
- 配置：最多 30 epochs、batch 8、640、AdamW、lr0 5e-5、weight decay 0.0005、warmup 1 epoch、seed 42、AMP。
- `results.csv` 实际记录 11 轮；最佳第 1 轮 mAP50 0.55832、mAP50-95 0.39825。
- 后续 mAP50-95 下降，最后一轮为 0.38974。
- 用户补充记录 AP@0.75 为 0.433；该值未出现在训练 CSV 中，应按历史记录注明。

相对用户提供的官方基线，mAP50-95 从 0.408 降至 0.39825，下降约 0.010（1 个 AP 点），mAP50 也低于 0.569。**本次微调没有带来整体精度提升。** 可能原因包括仅使用 10% 训练数据、最佳轮次过早、后续过拟合或训练/评估配置差异；这些是需要后续实验验证的假设，不作为已证实原因。

`runs/exp03_coco_finetune/` 只有 `args.yaml`，没有结果文件，记为未留下训练结果。

### 6.5 EXP05 评估产物

`runs/detect/runs/` 包含 baseline PT、两组 baseline ONNX 和 finetune ONNX 的预测及可视化。两组 baseline ONNX 的 `predictions.json` SHA256 完全相同，属于重复结果；原文件保留。目录没有独立指标摘要，不能只凭预测文件声称 PT/ONNX 全量精度完全一致。

## 7. Windows 环境核实

实际完成训练/ONNX 工作的环境为 `D:\YOLO_Project\.venv`：

| 组件 | 已核实版本 |
|---|---|
| Python | 3.11.6 |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| CUDA（PyTorch 构建） | 12.6 |
| Ultralytics | 8.4.231 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |
| PyYAML | 6.0.5 |

GPU 已识别为 NVIDIA GeForce RTX 4060 Laptop GPU，CUDA 可用。

当前全局 Python 3.11.6 使用 PyTorch 2.12.1+CPU，且未安装 Ultralytics、ONNX、ONNX Runtime、FastAPI、PyQt6 或 pytest。两套环境不能混用。整理后的依赖文件以历史项目环境为准。

## 8. Git 与安全检查

- 当前分支：`main`。
- 提交数：0；已跟踪文件：0。
- 远程仓库：未配置。
- 原始根目录无 `.gitignore`，直接 `git add .` 会尝试纳入数据集、实验和模型。
- 数据集约 41 GB，实验约 850 MB；多个 ZIP 和预测 JSON 超过 GitHub 100 MB 单文件限制。
- 源码和配置中未检出常见密钥、Token、密码或私钥模式。
- 本地绝对路径存在于数据配置和历史实验 `args.yaml`。前者应改为可移植配置，后者作为实验证据保留。
- 尚未发现需要上传的 `.env` 文件；后续必须保持秘密文件排除规则。

## 9. 发现的问题与调整建议

| 优先级 | 问题 | 调整方案 |
|---|---|---|
| 高 | 无 `.gitignore`，数据/实验/模型均未排除 | 在任何暂存操作前添加完整规则并检查大文件 |
| 高 | 无 README、LICENSE、依赖清单 | 根据真实功能、环境和用户选择的 MIT 许可补齐 |
| 高 | 基线与 ONNX 评估缺少完整摘要 | 明确证据来源，不补造指标；后续统一评估流程 |
| 中 | 数据配置硬编码绝对路径 | 改为可移植相对路径并验证解析 |
| 中 | 数据脚本名称容易让人误以为检查完整 COCO | 移动数据检查脚本并增加显式 `--data`，默认仍保留 COCO128 行为 |
| 中 | 根目录混放样图与结果图 | 移入 `assets/demo` 和 `assets/results`，同步文档/测试引用 |
| 中 | 核心推理没有自动化测试 | 添加预处理、后处理和本地 ONNX 轻量测试，不改核心逻辑 |
| 中 | 多个模块目录为空 | README 标为 Planned，不创建空壳实现 |
| 低 | 重复预测、cache、`.part`、`.DS_Store`、视频 | 原样保留并忽略，记录用途或来源限制 |
| 低 | `runs/detect/runs` 嵌套较深 | 保留历史目录，避免大规模移动破坏可追溯性 |

## 10. 尚未完成与验证边界

- TensorRT Engine 构建、FP32/FP16 对比和 TensorRT Python 推理：Planned / NOT TESTED。
- Jetson 端实际部署与摄像头实时检测：Planned / NOT TESTED。
- FastAPI 后端：Planned / NOT TESTED。
- PyQt6 GUI：Planned / NOT TESTED。
- 正式延迟、FPS、吞吐量和稳定性基准：尚无结果 / NOT TESTED。
- 本次仅做真实单图 ONNX 冒烟验证，不把单次耗时作为性能结论。
