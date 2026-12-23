# GitHub 公开发布检查清单

## 已完成的本地检查

- [x] Git 仓库已存在，原状态为 `main`、无提交、无远程仓库；未改写历史。
- [x] 已创建 `.gitignore`、`.gitattributes` 和 `.env.example`。
- [x] `datasets/`、`data/`、`runs/`、虚拟环境、实验缓存和录像已排除。
- [x] `*.pt`、`*.pth`、`*.onnx`、`*.engine`、`*.plan`、`*.trt` 已排除，本地文件未删除。
- [x] `.env`、`.env.*`、PEM 和 key 文件已排除，`.env.example` 保留。
- [x] README、源码、配置、文档、测试和 `assets/results` 精选图片未被忽略。
- [x] 使用 `git check-ignore` 验证了数据、runs、模型、虚拟环境、秘密文件和录像规则。
- [x] 当前 Git 跟踪文件为 0，不存在历史中已经纳入的大文件。
- [x] 未跟踪且未忽略的文件中没有超过 100 MiB 的文件。
- [x] 当前源码和数据配置未检出硬编码本地绝对路径；历史 `runs/**/args.yaml` 原样保留且被忽略。
- [x] 源码、配置和文档扫描未发现真实密钥；匹配文本仅为“non-secret”等说明。
- [x] README、README_CN、MIT LICENSE、Windows/Jetson 依赖说明已添加。
- [x] 主环境 50 项测试结果为 `OK (skipped=4)`；独立应用环境 8 项 FastAPI/WebSocket/前端/GUI 测试全部通过，两个真实 CLI 推理结果保持一致。
- [x] 本地 Markdown 相对链接检查通过。
- [x] 完整 COCO val2017 的 baseline/fine-tuned PT 与 ONNX 评估已完成，面积 AP 和逐类别结果见 `docs/UNIFIED_EVALUATION.md`。
- [x] 轻量 CI 依赖在独立环境实际安装，53 项测试结果为 `OK (skipped=4)`；GitHub Actions 远程执行仍待推送后验证。
- [x] Jetson 实机命令手册和模型 Release 材料已准备，未声称实机执行。
- [x] 本次测试生成的临时结果图已清理。
- [x] 未执行 `git push`、远程仓库创建或远程分支修改。

## 首次公开前人工复核

- [ ] 阅读 `git status --short` 和最终暂存 diff，确认只包含预期文件。
- [ ] 决定是否公开根目录 `YOLO26-EdgeVision.docx`。它是原始设计文档，不参与代码运行；本次未删除或忽略该文档。
- [ ] 检查示例图片和实验图是否符合公开展示要求；COCO 原始数据仍不得上传。
- [ ] 确认 GitHub 账号、仓库名称、可见性和默认分支。
- [ ] 确认 MIT 项目许可与第三方依赖/模型的分发方式；模型 Releases 单独审查 Ultralytics 许可。
- [ ] 确认 README 中的 Planned / NOT TESTED 状态仍与实际一致。
- [x] 已从 GitHub 干净克隆并创建新环境；依赖安装、`pip check` 和无模型测试通过。
- [ ] 若发布模型，准备独立 Release、SHA256、来源、导出配置和许可说明；不要把权重直接提交到 Git 历史。

## 建议的本地暂存检查

以下命令仅供用户审查后执行，本次没有执行暂存、提交或推送：

```bash
git status --short
git add .
git diff --cached --check
git diff --cached --stat
git ls-files
```

确认 `git ls-files` 不包含 `datasets/`、`runs/`、`weights/`、PT、ONNX、Engine、虚拟环境或秘密文件后，再自行决定提交。

## GitHub Releases 模型方案

建议每个 Release 包含：

- `yolo26n_baseline.pt` 和 `yolo26n_baseline.onnx`，或仅发布实际需要的格式。
- `yolo26n_coco_finetune.pt` 和 `yolo26n_coco_finetune.onnx`。
- 对应 SHA256 文件。
- 模型来源、训练数据、关键配置、ONNX IO、评估结果及证据目录说明。
- Ultralytics/模型许可说明和项目 MIT 许可的边界。

当前微调模型精度低于官方基线，Release 应将其标为实验模型，不作为推荐精度基线。具体资产、哈希和发布步骤见 [MODEL_RELEASE.md](MODEL_RELEASE.md)。Jetson 实机操作见 [JETSON_WORKFLOW.md](JETSON_WORKFLOW.md)。

## 验证边界

以下项目在公开发布前仍应保持 NOT TESTED，除非补充真实测试记录：

- Jetson AGX Orin 实机部署。
- TensorRT FP32/FP16 Engine 构建、推理和精度对比。
- 摄像头实时视频采集与端到端 FPS。
- FastAPI/PyQt6 与真实 Jetson 视频流的联机运行；本地 REST/WebSocket 和离屏 GUI 已测试。
- TensorRT 延迟、摄像头 FPS、内存、功耗和长时间稳定性基准；ONNX CPU 单图微基准已完成。
