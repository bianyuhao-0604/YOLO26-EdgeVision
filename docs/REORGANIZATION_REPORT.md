# YOLO26-EdgeVision 工程化整理报告

## 1. 原始项目结构

整理前项目已经包含完整本地数据、模型和实验产物，但源码数量较少，Git 尚无提交，也没有忽略规则、README、LICENSE 或依赖清单。

```text
YOLO26-EdgeVision/
├── .git/
├── assets/annotation_sample.jpg
├── backend/                       # 空
├── benchmarks/                    # 空
├── configs/coco_local.yaml
├── datasets/                      # coco、coco128、ZIP、cache，约 41 GB
├── deployment/models/             # 两个 PT、两个 ONNX
├── docs/                          # 空
├── export/                        # 空
├── frontend/                      # 空
├── inference/onnx_detector.py
├── runs/                          # 训练、评估、预测、视频，约 850 MB
│   ├── exp00_baseline/
│   ├── exp02_coco_pilot/
│   ├── exp03_coco_finetune/
│   ├── exp03_coco_finetune-2/
│   └── detect/
├── scripts/
│   ├── check_dataset.py
│   └── visualize_labels.py
├── tests/                         # 空
├── training/                      # 空
├── weights/yolo26n.pt
├── YOLO26-EdgeVision.docx
├── baseline_result.jpg
├── bus.jpg
└── finetune_result.jpg
```

完整原始审查、模型大小、哈希关系、实验来源和环境信息见 [PROJECT_AUDIT.md](PROJECT_AUDIT.md)。

## 2. 调整后的项目结构

```text
YOLO26-EdgeVision/
├── .git/
├── .env.example
├── .gitattributes
├── .gitignore
├── assets/
│   ├── annotation_sample.jpg
│   ├── demo/
│   │   └── bus.jpg
│   └── results/
│       ├── baseline_result.jpg
│       ├── finetune_result.jpg
│       ├── exp00_baseline_pr_curve.png
│       ├── exp03_coco_finetune_confusion_matrix_normalized.png
│       ├── exp03_coco_finetune_pr_curve.png
│       └── exp03_coco_finetune_training_curves.png
├── backend/                       # Planned，未创建空壳代码
├── benchmarks/                    # Planned，未创建空壳代码
├── configs/
│   └── coco_local.yaml            # 改为可移植数据集路径
├── datasets/                      # 原样保留，Git 忽略
├── deployment/
│   └── models/                    # 原样保留，模型被 Git 忽略
├── docs/
│   ├── PROJECT_AUDIT.md
│   ├── GITHUB_RELEASE_CHECKLIST.md
│   ├── REORGANIZATION_REPORT.md
│   ├── architecture.md
│   ├── benchmark.md
│   ├── deployment.md
│   ├── development_log.md
│   ├── export.md
│   └── training.md
├── export/                        # Planned，未创建空壳代码
├── frontend/                      # Planned，未创建空壳代码
├── inference/
│   └── onnx_detector.py           # 已验证核心逻辑未修改
├── requirements/
│   ├── jetson.txt
│   └── windows.txt
├── runs/                          # 原样保留，Git 忽略
├── scripts/
│   └── visualize_labels.py
├── tests/
│   ├── test_onnx.py
│   ├── test_postprocess.py
│   └── test_preprocess.py
├── training/
│   └── dataset_check.py
├── weights/                       # 原样保留，Git 忽略
├── LICENSE
├── README.md
├── README_CN.md
├── YOLO26-EdgeVision.docx          # 原始文档保留
└── requirements.txt
```

`backend/`、`benchmarks/`、`export/`、`frontend/` 仍为空目录。Git 默认不跟踪空目录，它们作为本地开发边界保留，不通过占位文件伪装功能。

## 3. 文件移动记录

| 原路径 | 新路径 | 引用处理 |
|---|---|---|
| `bus.jpg` | `assets/demo/bus.jpg` | README、测试和 ONNX 示例命令已使用新路径 |
| `baseline_result.jpg` | `assets/results/baseline_result.jpg` | README 图片链接已更新 |
| `finetune_result.jpg` | `assets/results/finetune_result.jpg` | README 图片链接已更新 |
| `scripts/check_dataset.py` | `training/dataset_check.py` | README/文档命令已更新；增加显式 `--data`，默认仍为 `coco128.yaml` |

以下文件是从实验目录复制的精选公开图片，原实验文件仍在原位置：

| 来源 | 新文件 |
|---|---|
| `runs/exp00_baseline/BoxPR_curve.png` | `assets/results/exp00_baseline_pr_curve.png` |
| `runs/exp03_coco_finetune-2/results.png` | `assets/results/exp03_coco_finetune_training_curves.png` |
| `runs/exp03_coco_finetune-2/BoxPR_curve.png` | `assets/results/exp03_coco_finetune_pr_curve.png` |
| `runs/exp03_coco_finetune-2/confusion_matrix_normalized.png` | `assets/results/exp03_coco_finetune_confusion_matrix_normalized.png` |

其他调整：

- `configs/coco_local.yaml` 的数据路径由本地绝对路径改为 `path: coco`。
- 已通过 Ultralytics `check_det_dataset(..., autodownload=False)` 验证其解析为 `D:\YOLO26-EdgeVision\datasets\coco`，训练/验证清单和 80 类读取正确。
- `inference/onnx_detector.py` 未修改。
- 历史 `runs/**/args.yaml` 中的绝对路径未修改，作为实验证据保留且不会上传。

## 4. 删除记录

**原始文件零删除。** 未删除任何模型、ONNX、数据集、实验结果、重复预测、缓存、`.part`、视频、源码、配置或原始文档。

本次验证新建了 `runs/reorganization_baseline_check.jpg` 和 `runs/reorganization_finetune_check.jpg`，读取确认可视化正确后已清理这两个临时文件。已有结果图没有被覆盖。

两个长时间无响应的只读目录计数进程被停止，没有产生输出文件或修改项目内容；已有 `du` 结果和本地清单用于审查。

## 5. GitHub 上传建议

### 可以上传

- `inference/`、`training/`、`scripts/`、`tests/` 中的 Python 源码。
- `configs/coco_local.yaml`。
- `README.md`、`README_CN.md`、MIT `LICENSE`。
- `requirements.txt`、`requirements/windows.txt`、`requirements/jetson.txt`。
- `.gitignore`、`.gitattributes`、`.env.example`。
- `docs/` 中的审查、技术、发布和整理文档。
- `assets/` 中经过筛选的样图、推理结果和实验曲线。
- 根目录 `YOLO26-EdgeVision.docx` 可由项目所有者在最终人工审阅后决定是否公开；代码不依赖它。

### 不应上传到 Git 历史

- `datasets/`、`data/`、COCO ZIP、图片、标签和 cache。
- `runs/`、wandb、mlruns、TensorBoard 输出和训练缓存。
- `weights/` 和 `deployment/models/` 中的 PT/ONNX。
- 所有 `*.pt`、`*.pth`、`*.onnx`、`*.engine`、`*.plan`、`*.trt`。
- 虚拟环境、IDE 配置、Python cache。
- 摄像头录像和 `runs/detect/predict-*/*.avi`。
- `.env`、密钥、Token、密码、SSH 私钥、PEM/key 文件。
- 超过 100 MiB 的预测 JSON 或其他大文件。

当前未跟踪且未忽略的候选文件中没有超过 100 MiB 的文件。Git 没有已跟踪历史文件，因此不存在需要从历史中清理的大型文件。

### 模型发布方案

模型应通过独立 GitHub Releases 或受控文件传输发布，并附 SHA256、来源、配置、IO、指标和许可说明。当前微调模型精度低于官方基线，应标为实验模型。不要通过重写 Git 历史或直接提交权重解决模型分发问题。

详细发布前检查见 [GITHUB_RELEASE_CHECKLIST.md](GITHUB_RELEASE_CHECKLIST.md)。本次未执行 `git add`、`git commit`、远程仓库创建或 `git push`。

## 6. 代码检查结果

| 检查 | 结果 | 说明 |
|---|---|---|
| Python 语法 | PASS | 6 个实际源码/测试文件均通过 `compile()`，未生成 pycache |
| Import | PASS | 推理、数据检查和标注可视化模块均导入成功 |
| 依赖一致性 | PASS | 历史项目环境 `pip check` 报告无 broken requirements |
| 单元与集成测试 | PASS | `unittest` 共 6 项，全部通过 |
| ONNX IO 兼容性 | PASS | 两者输入输出签名相同，输出 float32 且全部为有限值 |
| 真实 CLI 推理 | PASS | baseline/fine-tuned 均返回 5 个检测框，图像写出和读取检查通过 |
| COCO 配置 | PASS | 相对路径解析正确，train/val 清单与 80 类可读取 |
| COCO128 数据检查 | PASS（有数据记录） | 128 图片、128 标签、929 对象、0 非法标签、2 个缺失同名标签 |
| 路径引用 | PASS | 当前源码/配置未检出本地绝对路径；旧文件引用已更新 |
| Markdown 本地链接 | PASS | README 和 docs 中引用的本地文件均存在 |
| 敏感信息扫描 | PASS | 未发现真实秘密；仅匹配到说明性“non-secret”等文本 |
| Git 忽略规则 | PASS | 数据、runs、模型、虚拟环境和秘密排除；公开素材保留 |
| 大文件检查 | PASS | 提交候选中无超过 100 MiB 文件 |
| 临时文件清理 | PASS | 本次推理检查图片已删除，无 `__pycache__` 遗留 |

测试命令：

```bash
python -m unittest discover -s tests -v
```

结果：`Ran 6 tests ... OK`。

### 未执行或无法执行

- 全量 COCO 训练与重新评估：按保护要求未执行。
- 全量 COCO 逐标签检查：未执行；仅验证配置解析和 COCO128 轻量检查。
- `scripts/visualize_labels.py` 的 GUI 运行：NOT TESTED，避免覆盖已有标注样图；模块导入通过，已有图片已检查。
- Jetson AGX Orin 实机测试：NOT TESTED。
- TensorRT FP32/FP16 构建、推理与精度测试：NOT TESTED。
- 摄像头实时采集与端到端 FPS：NOT TESTED。
- FastAPI、PyQt6：功能尚未实现，NOT TESTED。
- 正式延迟、FPS、吞吐量、内存、温度、功耗和长时间稳定性：NOT TESTED。

## 7. 尚未完成的功能

| 功能 | 当前状态 |
|---|---|
| 受控 PT/ONNX 全量精度一致性报告 | In Progress；有预测和曲线，缺完整统一摘要 |
| 可复现训练/导出封装脚本 | Planned；当前使用文档中的 Ultralytics CLI |
| TensorRT detector 与 Engine 构建 | Planned |
| Jetson 摄像头实时检测 | Planned |
| FastAPI 后端 | Planned，目录为空 |
| PyQt6 GUI | Planned，目录为空 |
| ONNX/TensorRT Benchmark 脚本 | Planned，目录为空 |
| FP32/FP16 精度和性能对比 | Planned / NOT TESTED |
| GitHub 模型 Release | Planned，未上传 |

实验结论保持不变：当前微调最佳 mAP50-95 为 0.39825，低于用户记录的官方基线 0.408，不能作为性能提升宣传。

## 8. 下一阶段开发建议

1. **先统一评估证据**：在相同 val2017、输入尺寸、输出头和阈值下生成 baseline/fine-tuned PT/ONNX 摘要，保存配置、逐类别 AP 和环境信息。
2. **改进微调实验**：围绕训练数据比例、学习率、早停、增强和小目标误差做受控实验；官方基线继续作为参照。
3. **补可复现命令封装**：实现训练和导出 CLI，默认使用新目录并拒绝覆盖已有模型。
4. **先验证 TensorRT FP32**：在 Jetson 本机构建 Engine，对齐当前预处理、输出和坐标约定，再开展 FP16。
5. **建立基准后再谈性能**：分别测 Engine 延迟与端到端 FPS，记录 P50/P95、精度和资源消耗。
6. **实现单进程摄像头链路**：单一采集/推理工作线程、最新帧队列和可恢复异常处理。
7. **再增加服务与 GUI**：FastAPI 先提供状态和检测结果流，PyQt6 后接入，最后做断连、重连和稳定性测试。
8. **公开发布复核**：确认原始 DOCX、示例图片和第三方许可，再从干净克隆验证安装与测试，最后由用户自行提交和推送。

## 结论

项目已完成增量工程化整理，具备 GitHub 公开发布候选状态。源码、文档、测试和精选图片可以进入人工暂存审查；数据、模型和实验大文件已被有效排除。所有原始实验资产仍在本地，未执行任何远程操作。

## 后续开发补充

在首次发布之后，项目已实现统一 PT/ONNX 评估、安全训练/ONNX 导出、TensorRT FP32/FP16 构建与推理代码、ONNX CPU Benchmark、Jetson 摄像头 Demo、FastAPI 和 PyQt6。当前验证状态如下：

- 主环境 50 项测试 `OK (skipped=4)`，独立应用环境 8 项测试全部通过。
- COCO128 PT/ONNX 冒烟评估、真实安全 ONNX 导出、ONNX CPU 微基准、FastAPI REST/WebSocket 和离屏 GUI 已验证。
- 完整 COCO val2017 统一评估、实际训练、Jetson/TensorRT 执行、物理摄像头、实时服务/GUI 联机及硬件性能仍为 NOT TESTED。
- 最新结果和限制以 `README.md`、`docs/development_log.md`、`docs/architecture.md`、`docs/deployment.md` 和 `docs/benchmark.md` 为准；本报告前半部分保留初次整理时的历史状态。
