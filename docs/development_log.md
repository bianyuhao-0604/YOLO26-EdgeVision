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

## 2026-12-22 — 统一评估、边缘部署与应用实现

### 统一评估与安全封装

- 实现 `training/evaluate.py`，统一 PT/ONNX `val` 调用、模型 SHA256、环境、参数、逐类别 mAP50-95 和 JSON 报告；输出与产物目录默认拒绝覆盖，当前固定形状 ONNX 要求 batch 1。
- 在本地 COCO128 上真实验证：PT（batch 8、RTX 4060）mAP50 0.653967、mAP50-95 0.488945；ONNX（batch 1、CPU）mAP50 0.640725、mAP50-95 0.477408。两者仅作冒烟记录，不作为完整 COCO 或通用精度差异结论。完整 COCO val2017 统一评估 NOT TESTED。
- 修复相对 `project` 被 Ultralytics 加上 `runs/detect` 的路径问题，报告和实际产物目录已验证一致。
- 实现 `training/train.py`，仅执行 dry-run，没有启动训练。实现 `export/export_onnx.py`，真实导出 `runs/verification/export/baseline_verification.onnx`，原 PT 哈希未变，新模型返回 5 个检测框，重复导出被拒绝且目标哈希未变。

### TensorRT、Benchmark 与摄像头

- 实现 `export/build_engine.py`：FP32 使用 `--noTF32`，FP16 使用 `--fp16`，拒绝覆盖 Engine；仅执行 dry-run，Jetson 构建 NOT TESTED。
- 新增共享预处理/后处理，与已验证 ONNX 实现做等价测试，原 `onnx_detector.py` 未修改。
- 实现 `inference/tensorrt_detector.py` 的固定形状 FP32/FP16 IO、CUDA 拷贝、异步执行、计时和资源释放；测试使用伪 TensorRT/CUDA 后端，真实 TensorRT NOT TESTED。
- 实现 Benchmark，执行 20 次预热和 100 次重复单图 CPU 测量：baseline 平均总耗时 18.720 ms、P95 21.087 ms、吞吐 53.42 FPS；fine-tuned 平均 19.313 ms、P95 22.217 ms、吞吐 51.78 FPS。原始报告位于 `runs/verification/benchmarks/`。这些不是 Jetson 或摄像头 FPS。
- 实现 `deployment/jetson/camera_demo.py` 最新帧队列、丢帧统计、检测绘制、端到端 FPS 和资源清理；仅通过伪摄像头测试，物理摄像头 NOT TESTED。

### FastAPI 与 PyQt6

- 实现 `DetectionService`、FastAPI REST 和 WebSocket JPEG 流，以及 PyQt6 接收线程、检测框/标签绘制、检测数量、耗时和 FPS 显示。
- 独立应用验证环境使用 FastAPI 0.168.4、Uvicorn 0.58.0、websocket-client 1.9.2、httpx2 2.18.1、PyQt6 6.12.2，版本记录在 `requirements/app.txt`，未修改原项目环境。
- REST、WebSocket、前端协议、接收线程和离屏 GUI 测试通过。修复了无新帧时 WebSocket 循环可能造成关闭阻塞的问题，并回归通过。
- 在端口 54321 上执行真实 Uvicorn `/health`、`/api/status` 请求，分别返回 `{"status":"ok","running":false}` 和未运行状态。8765/8766 已被其他服务占用，未使用。验证服务随后关闭。
- Qt 离屏测试报告独立环境缺少字体目录警告，测试仍通过。真实 Jetson 视频流、GUI 摄像头会话和长时间稳定性 NOT TESTED。

### 最终回归

- 主项目环境：50 项测试结果为 `OK (skipped=4)`；4 项跳过均为可选 FastAPI/PyQt6 依赖未安装。
- 独立应用环境：上述后端、前端和 GUI 相关 8 项测试全部通过，`pip check` 无 broken requirements。
- 33 个实际 Python 文件语法检查通过。
- 原始 baseline/fine-tuned ONNX 均保持 5 个检测框，首框 bus 置信度分别仍为 0.92534554 和 0.95246589。
- 独立应用验证目录已清理。未下载数据、未训练、未覆盖原始模型，未执行 git push。

## 2026-12-22 — 完整 COCO 统一评估与并行发布材料

- 在全部 5,000 张 COCO val2017 图片上完成 baseline/fine-tuned PT 与 ONNX 评估，没有下载数据或启动训练。
- Baseline PT：mAP50 0.568576、mAP50-95 0.408037、AP75 0.443122，AP small/medium/large 为 0.211854/0.448544/0.589121。
- Fine-tuned PT：mAP50 0.558596、mAP50-95 0.398544、AP75 0.433197，AP small/medium/large 为 0.204524/0.438879/0.578427。
- Baseline ONNX：mAP50 0.558169、mAP50-95 0.402782、AP75 0.436473，AP small/medium/large 为 0.197796/0.442315/0.583630。
- Fine-tuned ONNX：mAP50 0.546313、mAP50-95 0.389176、AP75 0.421563，AP small/medium/large 为 0.189417/0.429304/0.567708。
- Fine-tuned PT 相比 baseline PT 的 mAP50-95 下降 0.00949，三个目标尺度均下降；微调没有精度提升。Baseline ONNX 比对应 PT 低 0.00525，fine-tuned ONNX 比对应 PT 低 0.00937，后端差异待逐图分析。
- 使用更新后的评估脚本补跑两个 PT 并生成全新 `*_complete.json`，面积 AP 直接来自 `results.area_ap`，未手工覆盖早期报告。统一分析见 `docs/UNIFIED_EVALUATION.md`。
- 新增 `docs/JETSON_WORKFLOW.md`，覆盖 Jetson 环境检查、模型哈希、FP32/FP16、Benchmark、摄像头、FastAPI/PyQt6 和结果回传命令；实机步骤保持 NOT TESTED。
- 新增 `.github/workflows/tests.yml` 和 `requirements/ci.txt`。在独立轻量环境实际安装并运行 53 项测试，结果为 `OK (skipped=4)`；环境已清理。GitHub Actions 远程执行尚未验证。
- 新增 `docs/MODEL_RELEASE.md` 和 `deployment/SHA256SUMS`，记录四个模型的大小、哈希、来源、完整评估和发布检查事项；未实际上传 Release。
- 主环境最终回归 53 项测试结果为 `OK (skipped=4)`。未执行 git push。

## 2026-12-22 — Jetson TensorRT FP32 实机验证

- 系统 `/usr/bin/python3` 可导入 TensorRT 10.3.0，但最初 Conda Python 和 `cuda-python 13.4.4` 与 Jetson 驱动 540.4.0/CUDA 12.6 不兼容。使用 `/usr/bin/python3` 创建 `.venv-jetson`，并在隔离环境安装 `cuda-python==12.6.*` 后解决。
- `baseline_fp32_verification.engine` 单图推理返回 5 个检测框，bus 置信度 0.92534542，与 Windows ONNX 基本一致。
- 真实 FP32 Benchmark 使用 50 次预热和 500 次测量：平均总耗时 35.808 ms、P50 36.552 ms、P95 38.081 ms、重复单图吞吐 27.93 FPS；预处理平均 12.822 ms，推理及传输平均 22.200 ms，后处理平均 0.786 ms。
- Engine SHA256 为 `a26dc4174b0ad0cebf9f2ba58ed6c64dd619493706af39ee4c9afbc8850f1d73`。原始报告由用户从 Jetson 提供，未重新编造指标。
- `requirements/jetson.txt` 已将 `cuda-python` 固定为 `12.6.*`，Jetson 手册改用系统 Python 和 `.venv-jetson`。
- FP16、物理摄像头和端到端 FPS 仍为 NOT TESTED。

## 2026-12-22 — Jetson TensorRT FP16 Benchmark

- 用户提供真实 `baseline_fp16_benchmark.json`，测量配置与 FP32 相同：50 次预热、500 次测量、Python 3.10.12、TensorRT 10.3.0。
- FP16 平均总耗时 22.470 ms、P50 22.703 ms、P95 23.334 ms、重复单图吞吐 44.50 FPS；预处理平均 10.805 ms，推理及传输平均 11.010 ms，后处理平均 0.655 ms。
- 与 FP32 相比，FP16 平均总耗时约加速 1.59×，推理及传输时间约加速 2.02×。
- FP16 Engine SHA256 为 `8f4f170b0f294451be2ffdd5030fcf3e327493c50cb0788abf1fabb32055d670`。
- FP16 精度对比、物理摄像头、端到端 FPS、内存、温度和功耗仍为 NOT TESTED。

## 2026-12-22 — Jetson 物理摄像头 FP16 验证

- `baseline_fp16_camera.json` 记录 `frames=1000`、`captured_frames=1000`、`dropped_frames=0`、`camera_status=EXECUTED`。
- 启用 OpenCV 显示时，1,000 帧耗时 199.798 秒，端到端 FPS 为 5.005。该结果包含窗口显示开销，不能与重复单图 Benchmark 的 44.50 FPS 混为一谈。
- 最后一帧预处理/推理/后处理/总耗时为 8.508/11.314/0.510/20.331 ms；单帧值不代表平均性能。
- Headless 摄像头吞吐、FP16 精度对比、FastAPI/PyQt6 实时视频流和长时间稳定性仍待验证。

## 2026-12-22 — Jetson Headless 摄像头验证

- `baseline_fp16_camera_headless_v2.json` 记录 391 帧、78.512 秒、4.980 FPS、无丢帧，读取流程在请求的 1,000 帧前因无数据包而结束。
- Headless 与显示模式 5.005 FPS 基本一致，当前瓶颈在采集帧率而非窗口显示。检测器单图吞吐高于实际相机输入。
- 最后一帧预处理/推理/后处理/总耗时为 16.258/11.037/0.854/28.149 ms，单帧值不作为平均性能。
- FastAPI/PyQt6 实时视频流、FP16 精度对比和长时间稳定性仍为 NOT TESTED。

## 2026-12-23 — 发布一致性与稳定性工具完善

- 修正中英文 README 中仍把 Jetson、TensorRT、摄像头和 Benchmark 写成 Planned/NOT TESTED 的过期描述，添加 GitHub Actions 徽章，并将 FastAPI/PyQt6 标为可选远程接口。
- 新增 `requirements/backend.txt` 和 `requirements/frontend.txt`，`requirements/app.txt` 作为组合入口；Jetson 后端与 Windows 桌面依赖分开安装。
- 新增 `benchmarks/compare_detections.py`，在相同图片上比较两个 TensorRT Engine 的 IoU、类别、置信度、漏检和新增框。该报告是一致性证据，不冒充 COCO mAP；5 项测试通过。
- 摄像头 Demo 新增 `--width`、`--height`、`--fps`、`--max-read-failures` 和 `--duration`，支持临时读取失败重试、累计失败计数、停止原因和定时稳定性运行；5 项摄像头测试通过。
- 新增 `docs/STABILITY.md` 和 `docs/DEMO.md`，提供 FP32/FP16 一致性、相机能力检查、2 小时稳定性、tegrastats 和真实演示素材采集步骤。
- FP16 标注数据精度、长稳测试和真实演示视频仍需在 Jetson 上执行并采集，保持 NOT TESTED；未生成虚假演示或指标。
