# Development Log

## 2026-12-18 — 项目与数据准备

- 建立 YOLO26-EdgeVision 项目设计文档和基础目录。
- 准备 COCO 2017、COCO128 及 YOLO26n 官方权重。
- 完成 COCO128 训练链路冒烟实验，留下权重、CSV 和可视化。

## 2026-12-21 — COCO 实验与 ONNX 验证

- 完成官方基线评估产物、COCO 10% 试点训练和当前微调实验。
- 当前微调最佳第 1 轮 mAP50 0.55832、mAP50-95 0.39825，低于用户记录的官方基线。
- 生成 baseline/fine-tuned PT 和 ONNX 部署文件。
- 两个 ONNX 均为 opset 17、固定 `[1,3,640,640]` 输入、`[1,1000,6]` float32 输出，包含端到端检测头。
- 实现并验证 `inference/onnx_detector.py`，留下 baseline/fine-tuned 可视化结果。

## 2026-12-22 — 工程化整理

- 完成全项目只读审查并生成 `docs/PROJECT_AUDIT.md`。
- 核实历史 Windows 环境及两个 ONNX 的真实推理；区分全局 CPU Python 与项目 CUDA 环境。
- 保留全部模型、数据集、实验、重复预测、缓存、视频和原始 DOCX。
- 将样图与精选结果整理到 `assets/demo`、`assets/results`；将数据检查脚本移至 `training/dataset_check.py` 并添加 `--data`。
- 将 COCO 配置改为可移植相对路径，验证其解析到本地 `datasets/coco`。
- 添加 `.gitignore`、`.gitattributes`、`.env.example`、MIT LICENSE 和分平台依赖文件。
- 添加预处理、后处理和 ONNX 集成测试，以及架构、训练、导出、部署和基准文档。
- 添加中英文 README，明确 Planned / NOT TESTED 功能和微调退化结果。

### 本次验证结果

- Python 语法检查：6 个实际源码/测试文件通过。
- 导入检查：`onnx_detector`、`dataset_check`、`visualize_labels` 通过。
- `pip check`：通过，无 broken requirements。
- `python -m unittest discover -s tests -v`：6 项全部通过。
- 两个 ONNX 的真实 CLI 推理：均通过，各输出 5 个检测框；结果图已读取检查，临时文件已清理。
- COCO128 数据检查：128 张图片、128 个标签、929 个有效对象、0 个非法标签、2 张缺少同名标签文件。
- Markdown 本地链接：通过。
- Git 忽略规则：通过；待提交范围无超过 100 MiB 文件。
- 全量 COCO 训练/评估、标签可视化 GUI、Jetson、TensorRT、摄像头、FastAPI、PyQt6 和正式性能测试：本次 NOT TESTED。

## 2026-12-22 — GitHub 干净克隆复现验证

- 从公开 GitHub 仓库克隆到独立临时目录，提交哈希为 `bec36c736194f8e9b665334131c6613fe08a9dfe`，与原仓库远程 `main` 一致。
- 检查 34 个 Git 跟踪文件：没有 `datasets/`、`runs/`、`weights/` 或 `deployment/models/` 内容，没有超过 100 MiB 的文件。
- 中英文 README、技术文档、源码和主要图片的 GitHub Raw 链接均返回 HTTP 200，本地 Markdown 相对链接全部有效。
- 使用 Python 3.11.6 创建独立 `.venv` 并按 `requirements/windows.txt` 安装，关键版本与项目记录一致，`pip check` 通过。
- 干净克隆运行 6 项测试：5 项通过，1 项 ONNX 集成测试因公开仓库不包含模型而按预期跳过；结果为 `OK (skipped=1)`。
- 推理、数据检查和标注可视化模块导入通过，数据检查 CLI `--help` 正常。
- 发现本机没有 Python Launcher，原 `py -3.11 -m venv .venv` 命令不可用；已验证 `python` 为 3.11.6，并将中英文 README 安装命令修正为 `python -m venv .venv`。
- 验证临时目录及隔离环境在测试完成后清理，不进入 Git。
