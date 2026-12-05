# Spike-Trace 命令行与架构手册

本文收纳环境安装、仓库目录结构与各模块 CLI 操作命令；项目当前状态与基线见 [README.md](../README.md)，数据与实验基线见 [docs/EXPERIMENTS.md](EXPERIMENTS.md)。

## 环境安装

需要 Python 3.10 或更高版本（自动依次选择 CUDA、Apple MPS 或 CPU）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

按需安装可选依赖：

```powershell
# 外部 YOLO 动作权重评估
python -m pip install -e ".[pretrained]"

# 球+姿态追踪与身份 OCR 流水线（onnxruntime + ultralytics）
python -m pip install -e ".[tracking]"

# 代码检查（ruff）
python -m pip install -e ".[dev]"
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

需要运行 `tools/*.mjs` 工作簿或证据工具时，安装 Node.js 并执行本地 bootstrap（仅创建被忽略的 `node_modules/`）：

```powershell
npm install --no-save --package-lock=false --ignore-scripts @oai/artifact-tool@2.8.52
```

---

## 核心目录结构

```text
Spike-Trace/
├─ AGENTS.md                     # 仓库协作、文档精简与 Git 安全规则
├─ README.md                     # 项目总览、当前状态快照与文档索引
├─ data/
│  ├─ annotations/               # 训练/复核清单、比赛元数据、rangitoto_round_01/ 六文件不可变 bundle
│  ├─ active-learning/rangitoto/ # 首轮主动学习选片、覆盖证据与 v2 复核输入
│  └─ validation/                # SoCal 独立验证绑定声明、半场映射、队列、真值草稿与锁定金标准
├─ docs/
│  ├─ CLI_GUIDE.md               # 本文：安装、架构与完整 CLI 手册
│  ├─ EXPERIMENTS.md             # 当前结构化实验基线与不可变数据审计
│  ├─ data-platform/             # SQLite、文件资产与导入导出设计
│  ├─ identity/                  # 球员身份与号码归属设计及组件接入建议
│  └─ product/                   # MVP 产品工作流设计
├─ examples/                     # 标注 CSV 格式示例
├─ outputs/                      # 本地生成输出（除明确纳入版本控制的补标/审计工作簿外均忽略）
├─ src/spiketrace/
│  ├─ cli.py                     # spiketrace 命令行总入口
│  ├─ court.py                   # 4 点 9m×18m 球场单应性标定与坐标投影
│  ├─ ball_pose.py               # 多帧排球追踪（VballNet/RAVEL）+ YOLO-Pose 抽取、融合与 .npz 缓存
│  ├─ contacts.py                # 平滑球轨 + 去重力物理拐点 + 场内球员 + RAVEL Touch 触球发现
│  ├─ contact_classifier.py      # 28 维 9m×18m 球+骨骼分类器、1-2-3 Viterbi 解码与状态机衔接
│  ├─ player_crop_classifier.py  # 10× 触球人紧致裁剪 R3D-18 视觉分类器与多模态融合
│  ├─ clip_reviewer.py           # 零依赖本地网页切片复核器（review-web）
│  ├─ rally_truth_reviewer.py    # prediction-blind 真值网页标注器（review-truth-web）
│  ├─ identity/                  # 球员身份旁路流水线
│  │  ├─ models.py               # 检测、轨迹、号码解析与身份分配契约（支持 target/usa）
│  │  ├─ tracker.py              # 固定机位 YOLO-Pose + BoT-SORT 与 CIE-LAB 色度纯度切分
│  │  ├─ ocr.py                  # 可插拔 RapidDet + PARSeq / RapidOCR 球衣号码识别
│  │  ├─ numbers.py              # 多帧 OCR 归一化与保守门禁聚合
│  │  ├─ pipeline.py             # 轨迹身份解析、OCR 跳变切分、同帧冲突降级、逐帧轨迹与结果导出
│  │  ├─ actor.py                # VballNet 球轨 + 2D Pose 主动作人归属（支持 BallContact 框直连与事件窗口判别）
│  │  ├─ review.py               # 本地交互身份复核服务与原子保存 identity_reviews.json
│  │  ├─ review_ui.html          # 身份复核网页界面（零外部依赖）
│  │  └─ events.py               # 已确认我方身份到 ActionEvent 的旁路关联
│  ├─ constants.py / domain.py / errors.py / timecode.py / video.py / manifest.py
│  ├─ ml.py / training.py / inference.py / events.py / metrics.py / outputs.py / pretrained.py
│  ├─ review.py / review_batch.py / dual_crop_review.py
│  ├─ active_learning_selection.py / active_learning_review.py / _active_learning_*.py
│  └─ validation_{contract,rallies,truth,inference,evaluation,outputs}.py
├─ tests/                        # 单元测试（含 tests/identity/test_identity.py）
└─ tools/
   ├─ review_identity.py         # 启动本地球员身份/OCR 交互复核窗口
   ├─ run_identity_benchmark_batch.py # 跨比赛批量身份 OCR 基准与审计
   ├─ audit_action_identity_join.py   # 动作事件与权威身份轨迹旁路联调审计
   ├─ run_primary_actor_audit.py      # VballNet 球轨 + Pose 主动作人归属实拍验证与可视化核对
   ├─ generate_smoke_dataset.py  # 人工图形冒烟视频生成
   └─ *_review*.mjs              # Rangitoto / 主动学习工作簿构建、校验与测试脚本
```

> 换行约定：`data/annotations/*.csv` 受 `.gitattributes` 保护固定为 CRLF，切勿手工转换换行，以免破坏既有基线 SHA-256。

---

## 四层球+姿态主线与本地复核

```powershell
# 1. 四点球场单应性标定
spiketrace calibrate-court --help

# 2. 抽取并融合多帧球轨与 YOLO-Pose 骨骼缓存（.npz）
spiketrace extract-ball-pose --help

# 3. 零训练触球事件发现
spiketrace detect-contacts --help

# 4. 多模态触球分类 + 1-2-3 Viterbi 序列解码
spiketrace predict-contacts --help

# 5. 本地网页切片复核器（自动循环播放事件前后 1.5s，数字键 1-7 确认落盘）
spiketrace review-web outputs\match_020\events.json --video data\videos\match_020.mp4

# 6. prediction-blind 真值网页标注器（无模型预测，实时写入 truth-draft.json）
spiketrace review-truth-web data\validation\socal_cup_c2_truth-draft.json `
  --queue data\validation\socal_cup_c2_gold_subset_queue.json `
  --video "data\SoCal Cup Final_ MVVC 17 Red vs C2 Attack 17-1, 06_15_2025 [9ESOXojmAGI].mp4"

# 7. 本地球员身份 / OCR 交互复核窗口
python tools\review_identity.py outputs\identity-run\identity_results.json
```

---

## SoCal Cup 独立验证工作流

目标队为 `C2 Attack 17-1 Elite`（`match_id: socal-cup-final-2025`），运行时将 `data/validation/socal_cup_c2_video.json` 中的路径与 `--video-root E:\Spike-Trace` 组合并重新校验 SHA-256。每次输出目录必须是新的空目录（完整目录约束与字段定义见 [data/validation/README.md](../data/validation/README.md)）：

```powershell
.venv\Scripts\spiketrace.exe freeze-validation-video `
  "data\SoCal Cup Final_ MVVC 17 Red vs C2 Attack 17-1, 06_15_2025 [9ESOXojmAGI].mp4" `
  data\validation\socal_cup_c2_binding.json `
  --repo-root . --video-root E:\Spike-Trace `
  --match-id socal-cup-final-2025 `
  --expected-sha256 b29e55cde114f5fda745349f86cc878d8abb81ba44ee430f467885bd7ce11c17

.venv\Scripts\spiketrace.exe prepare-validation-rallies `
  data\validation\socal_cup_c2_binding.json `
  data\validation\socal_cup_c2_queue.json `
  outputs\validation\socal-cup-c2-proxies `
  --repo-root . --video-root E:\Spike-Trace `
  --side-map data\validation\socal_cup_c2_side_map.json

.venv\Scripts\spiketrace.exe init-validation-truth `
  data\validation\socal_cup_c2_queue.json `
  data\validation\socal_cup_c2_truth-draft.json `
  --code-sha (git rev-parse HEAD)

.venv\Scripts\spiketrace.exe validate-validation-truth `
  data\validation\socal_cup_c2_binding.json `
  data\validation\socal_cup_c2_truth-draft.json `
  --repo-root . --video-root E:\Spike-Trace

.venv\Scripts\spiketrace.exe lock-validation-truth `
  data\validation\socal_cup_c2_binding.json `
  data\validation\socal_cup_c2_truth-draft.json `
  data\validation\socal_cup_c2_validation.json `
  data\validation\socal_cup_c2_validation.csv `
  --repo-root . --video-root E:\Spike-Trace `
  --code-sha (git rev-parse HEAD) --created-at "2026-09-04T00:00:00Z"

.venv\Scripts\spiketrace.exe verify-validation-truth `
  data\validation\socal_cup_c2_binding.json `
  data\validation\socal_cup_c2_validation.json `
  data\validation\socal_cup_c2_validation.csv `
  --repo-root . --video-root E:\Spike-Trace

.venv\Scripts\spiketrace.exe verify-validation-isolation `
  data\validation\socal_cup_c2_binding.json `
  --repo-root . --video-root E:\Spike-Trace `
  --manifest data\annotations\usa_germany_2024_annotations_expanded_batch_02.csv

.venv\Scripts\spiketrace.exe evaluate-validation `
  "data\SoCal Cup Final_ MVVC 17 Red vs C2 Attack 17-1, 06_15_2025 [9ESOXojmAGI].mp4" `
  data\validation\socal_cup_c2_validation.json `
  --truth-csv data\validation\socal_cup_c2_validation.csv `
  runs\rangitoto-r3d18-bootstrap\best.pt `
  outputs\validation\socal-cup-c2-baseline `
  --repo-root . --video-root E:\Spike-Trace `
  --manifest data\annotations\usa_germany_2024_annotations_expanded_batch_02.csv `
  --stride-seconds 0.4 --confidence-threshold 0.5 `
  --merge-gap-seconds 0.25 --min-event-seconds 0.2 `
  --batch-size 8 --device cuda

.venv\Scripts\spiketrace.exe verify-validation `
  outputs\validation\socal-cup-c2-baseline `
  --repo-root . --video-root E:\Spike-Trace
```

约束要点：
- 验证绑定、队列、真值和结果文件的 `format_version` 必须为严格 JSON 整数；锁定真值兼容 CSV 固定使用 UTF-8 BOM。
- 评估输出以不可覆盖的五文件 bundle 写入（`metrics.json`、`confusion_matrix.csv`、`predicted-events.json`、`predicted-events.csv`、`run-manifest.json`），带源视频与 checkpoint 的 SHA-256 交叉校验。

---

## 标注、训练、推理与复核（经典链路）

### 校验标注与检查视频

格式参考 [examples/annotations.example.csv](../examples/annotations.example.csv)（同一比赛视频不得跨越 `train`/`val`/`test`）：

```powershell
spiketrace validate-manifest data\annotations.csv
spiketrace inspect-video data\videos\match_001.mp4
```

标签口径：`receive` 仅表示直接接发球的第一次触球；`dig` 表示针对对方进攻的防守起球（不含拦网）；被动过网非进攻触球在复核层记为 `free_ball`（七类训练投影映射为 `background`，权威结果保留原值）。

### 训练 R3D-18

```powershell
# 常规训练（需包含独立 val 分区）
spiketrace train data\annotations.csv runs\r3d18-v01 `
  --model r3d18 --model-version action-r3d18-v0.1 --pretrained --epochs 20 --batch-size 4

# 可选 6 类纯视觉训练（将 receive/dig 投影为 underhand_pass，不修改原 CSV）
spiketrace train data\annotations.csv runs\r3d18-visual --model r3d18 --pretrained --visual-labels
```

仅在无独立 `val` 的早期 bootstrap 场景可显式传 `--allow-train-only`（训练集指标不得作为泛化成绩发布）。

### 整场滑窗推理与事件级评估

```powershell
spiketrace infer data\videos\match_020.mp4 runs\r3d18-visual\best.pt outputs\match_020 `
  --stride-seconds 0.4 --confidence-threshold 0.6 --crop 0,0,1280,430 `
  --auto-accept-confidence 0.80 --rally-gap-seconds 5.0 `
  --review-queue-output outputs\match_020\review_queue.json

# 事件级 tIoU（>=0.5）与逐类计数误差评估
spiketrace evaluate-events outputs\match_020\events.json data\annotations_val.csv --tiou-threshold 0.5
```

输出 `events.json`（format-2，含稠密 `window_index` 与 `source_window_indices`）和 UTF-8 BOM `events.csv`。

### 外部预训练 YOLO 兼容评估

```powershell
spiketrace evaluate-pretrained `
  data\annotations\usa_germany_2024_annotations_expanded_batch_01.csv `
  checkpoints\volleyball-actions.pt `
  outputs\pretrained-usa-germany-expanded-batch-01 `
  --frames-per-window 6 --confidence-threshold 0.25 --device cpu
```

标签映射：`spike -> attack`、`ball` 忽略，其余保留；输出严格七类 `metrics` 与六类 `compatibility_metrics`（不替代七类部署成绩）。

### 二次复核、双裁剪合并与主动学习 v2 发布

```powershell
# 生成与应用二次复核
spiketrace prepare-review data\annotations\usa_germany_2024_annotations.csv `
  data\annotations\usa_germany_2024_second_review.json outputs\second-review\usa_germany_2024_second_review.csv
spiketrace apply-review data\annotations\usa_germany_2024_annotations.csv `
  data\annotations\usa_germany_2024_second_review.json `
  data\annotations\usa_germany_2024_second_review_results.json `
  data\annotations\usa_germany_2024_annotations_second_reviewed.csv

# 双裁剪合并与只读验证（需两路 format-2 events.json）
spiketrace build-dual-crop-review outputs\far\events.json outputs\near\events.json outputs\review-out --repo-root .
spiketrace verify-dual-crop-review outputs\review-out\merged_candidates.json --csv outputs\review-out\merged_candidates.csv

# 主动学习 v2 证据合成、六文件不可覆盖发布与校验（重建时必须指定新空目录）
node tools\compose_active_review_evidence.mjs <selection.json> <review.xlsx> <overrides.json> <review-v2.json>
spiketrace apply-active-review-v2 <base.csv> <selection.json> <review-v2.json> <new-out-dir> --repo-root . --allow-missing-videos
spiketrace verify-active-review-bundle data\annotations\rangitoto_round_01 --repo-root .
```

---

## 冒烟测试与单元测试

```powershell
# 人工图形冒烟链路（仅验证工程闭环，不衡量真实排球准确率）
python tools\generate_smoke_dataset.py data\smoke
spiketrace train data\smoke\annotations.csv runs\smoke `
  --model tiny3d --model-version smoke-tiny3d-v0 `
  --epochs 1 --batch-size 6 --num-frames 4 --image-size 32 --window-seconds 1 --device cpu
spiketrace infer data\smoke\val_01.avi runs\smoke\best.pt outputs\smoke `
  --stride-seconds 0.5 --confidence-threshold 0 --device cpu

# 全量单元测试与代码风格检查
python -m unittest discover -s tests -v
ruff check src tests tools
```
