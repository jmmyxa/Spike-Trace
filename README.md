# Spike-Trace

Spike-Trace 是一个面向排球比赛视频的本地分析软件。长期目标是识别我方球员的技术动作，将事件归属到球衣号码，并形成可保存、复核和导出的球员数据。

## 当前状态（快照）

- **新四层主线已落地 `main`（球+姿态+场地单应性+紧致裁剪融合+1-2-3 Viterbi 解码）**：核心模块为 `court.py`、`ball_pose.py`、`contacts.py`、`contact_classifier.py`、`player_crop_classifier.py`，提供 `calibrate-court` / `extract-ball-pose` / `detect-contacts` / `predict-contacts` 四个 CLI 命令。
- **独立验证基线（锁定 SoCal 6 分钟 / 27 动作 `val`，零新增标注）**：
  - 锁定金标准：`data/validation/socal_cup_c2_validation.json`/`.csv`（三局均 `near`，通过 `verify-validation-truth` 与 `verify-validation-isolation` 门禁）。
  - 端到端实测（仅 111 条旧正样本、零 SoCal 标注）：三模型融合排球检出率 **`81.8%`**、`YOLO11s-Pose` **`88.2%`**；零训练触球发现召回 **`85.2%`（23/27）**（Contact F1 = `0.657`）；10× 触球人紧致裁剪 `R3D-18` 分类准确率 **`66.7%`**（Macro F1 = `0.545`）；完整 360 秒端到端多模态融合 + Viterbi 解码达到 **Event Macro F1 = `0.349`、`TP = 14/27（51.9%）`**（旧 214 条全半场 R3D-18 最优仅 `0.266`）。
- **球员身份与主动作人归属已落地 `main`**：包含 `identity/{tracker,ocr,pipeline,actor,review,review_ui.html}`（`yolo11s-pose.pt` + 固定机位 BoT-SORT + CIE-LAB 色度与 OCR 跳变切分 + `RapidDet + PARSeq` 球衣 OCR + 多帧防误确认门禁 + 同帧同号冲突降级 + 逐帧空间轨迹持久化）与本地交互复核窗口 `tools/review_identity.py`。跨比赛 7 回合人工核验（55 条已复核轨迹，未触碰 SoCal 验证集）自动确认精确率 **`100.0%`（34/34）**、覆盖率 **`79.1%`（34/43）**（Rangitoto 1080p 近端 `94.1%`）。新增 `identity/actor.py` 复用 `ball_pose.py`/`contacts.py` 三模型球轨、跨跳变速度拐点、骨骼距离、RAVEL 触球概率与上肢高度/景深重叠门禁，支持 `BallContact.player_bbox_xyxy` 直连与 `ActionEvent` 主动作人归属（美德 16 条真实动作实测 9 条确认、7 条弱信号/缺轨安全退回 `Unknown`，详见 `tools/run_primary_actor_audit.py`）。
- **下一步**：(1) 用 `detect-contacts` 扫 2–3 场新/未标比赛送入 `spiketrace review-web` 补标 1 轮（+300–500 条精准触球样本），将陌生球馆端到端 Event Macro F1 推上实用级 `0.65–0.75+`；(2) 在 `predict-contacts` 整场推理中串联 `match_contact_to_track` 输出带球员号码的事件账本。

## 技术路线（四层主线）

```text
1080p 原视频（固定机位）
├─ Layer 1 通用视觉感知：VballNet/RAVEL 排球追踪 + YOLO-Pose 骨骼追踪 + 4 点 9m×18m 球场单应性
├─ Layer 2 触球事件发现：平滑球轨物理拐点 + 场内球员距离 + RAVEL Touch → 定位 (t*, track_id*)
├─ Layer 3 局部多模态分类：10× 触球人紧致裁剪 R3D-18 + 28 维 9m×18m 球/骨骼 MLP
└─ Layer 4 序列化与闭环：1-2-3 Viterbi + 回合状态机 → identity/ 号码归属 → review-web / 独立 val 评估
```

## 文档导航

| 文档 | 说明 |
| --- | --- |
| [命令行与架构手册](docs/CLI_GUIDE.md) | 环境安装、目录结构、四层主线 / 复核 / 训练 / 推理 / SoCal 独立验证全部命令 |
| [实验基线与数据审计](docs/EXPERIMENTS.md) | 当前结构化基线对比表、数据集半场边界与不可变数据资产 SHA-256（覆写维护，不堆日志） |
| [工作规则](AGENTS.md) | 文档精简约束、人工复核入口与 Git 安全同步规则 |
| [独立验证说明](data/validation/README.md) | SoCal Cup 独立验证目录约束、提交边界与人工真值字段 |
| 设计文档 | [身份设计](docs/identity/2026-08-10-design.md) · [身份组件接入](docs/identity/2026-09-05-component-integration.md) · [产品工作流](docs/product/mvp-workflow-design.md) · [数据平台](docs/data-platform/README.md) |

## 快速开始

需要 Python 3.10+（推荐虚拟环境）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[tracking,dev]"
```

常用入口（完整参数见 [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md)）：

```powershell
# 运行全量单元测试
python -m unittest discover -s tests -v

# 启动动作切片本地网页复核器（1-7 数字键确认落盘）
spiketrace review-web outputs\match_020\events.json --video data\videos\match_020.mp4

# 启动球员身份 / OCR 本地复核窗口
python tools\review_identity.py outputs\identity-run\identity_results.json
```

## 已实现能力

- **数据契约与防泄漏隔离**：七类动作标签（`background`/`serve`/`receive`/`set`/`attack`/`block`/`dig`，支持 6 类纯视觉投影与旧模型兼容）；强制按完整比赛隔离 `train`/`val`/`test`，独立验证源视频与真值全链路哈希锁定。
- **四层球+姿态动作主线**：4 点球场单应性标定、多模型排球与骨骼抽取缓存、去重力物理触球发现、28 维球/骨骼分类器 + 10× 触球人紧致裁剪 R3D-18 多模态融合、1-2-3 触球 Viterbi 序列解码与回合状态机。
- **训练、推理与评估基线**：R3D-18/Tiny3D 训练与单次顺序解码滑窗推理、外部 Ultralytics YOLO 兼容评估、事件级 tIoU / 计数评估与五文件原子验证输出。
- **人工复核入口**：本地网页切片复核器（`spiketrace review-web`）、prediction-blind 真值标注器（`spiketrace review-truth-web`）、`.xlsx` 复核工作簿工具，以及球员身份本地交互复核窗口（`tools/review_identity.py`）。
- **球员身份旁路流水线**：固定机位 BoT-SORT 姿态追踪、CIE-LAB 色度纯度与 OCR 跳变切分、可插拔 `RapidDet + PARSeq` 球衣 OCR、防低置信/非花名册反超多帧门禁、同帧同号冲突降级及事件旁路关联。

## 当前限制

- 端到端动作识别仅在 111 条旧正样本上训练，陌生球馆 Event Macro F1（`0.349`）尚需 1 轮多场触球扩标才能进入实用级（`0.65–0.75+`）。
- 四层主线的触球人框（`player_bbox_xyxy`）尚未与 `identity/` 球衣号码轨迹自动串联成统一端到端输出。
- 球员统计引擎、SQLite 持久化、账户与完整前端应用尚未接入，仍处于设计契约阶段（见 `docs/data-platform/` 与 `docs/product/`）。
- 外部预训练权重（如 YOLO / VballNet / RAVEL / PARSeq）不随仓库分发，需本地获取并在再分发前自行确认对应开源协议。
