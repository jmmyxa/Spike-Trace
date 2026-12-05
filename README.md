# Spike-Trace

Spike-Trace 是一个面向排球比赛视频的本地分析软件。长期目标是识别我方球员的技术动作，将事件归属到球衣号码，并形成可保存、复核和导出的球员数据。

## 当前状态（快照）

- **新四层主线已正式落库 `main`（含多模态紧致裁剪与 1-2-3 回合 Viterbi 解码）**：已落地 `court.py`（4 点 `9m×18m` 球场单应性标定）、`ball_pose.py`（`VballNetV4c`/`GridV2b` + `RAVEL-VB-013` + `YOLO-Pose` 抽取与融合缓存）、`contacts.py`（平滑飞行轨 + 去重力物理拐点 + `9m×18m` 场内球员 + `RAVEL Touch` 联合触球发现）、`contact_classifier.py`（28 维 `9m×18m` 球+骨骼轻量分类器 + 1-2-3 触球 Viterbi 序列解码 + 回合状态机）和 `player_crop_classifier.py`（10× 触球人紧致裁剪 `R3D-18` 多模态视觉分类器），并提供 `calibrate-court` / `extract-ball-pose` / `detect-contacts` / `predict-contacts` 四个 CLI 命令。
- **已完成与实测基线（同一锁定 SoCal 6 分钟 / 27 动作独立 `val`，零新增标注）**：
  - 锁定金标准：`data/validation/socal_cup_c2_validation.json`/`.csv`（六类全覆盖 27 条 C2 动作 + 333 秒背景；已实查三局视频帧更正并重新锁定第 2 局半场为 `near`，三局均为 `near/near/near`，通过 `verify-validation-truth` 与 `verify-validation-isolation` 门禁）。
  - 旧 90 条单场 R3D-18 bootstrap：Event Macro F1 = `0.000`；旧 214 条全半场 R3D-18 最优 Event Macro F1 = `0.266`（`tIoU0.5=0.094`）。
  - **新四层主线端到端实测（仅 111 条旧正样本、零 SoCal 标注）**：
    - 排球检出率：单帧 YOLO `9.0%` → 三模型融合 **`81.8%`**（提升 **9.1 倍**）；`YOLO11s-Pose` 跨场馆检出率 **`88.2%`**。
    - 零训练触球发现（更正全 `near` 半场后）：**召回 `23/27 = 85.2%`**（`receive 5/5`、`set 5/5`、`block 3/3`、`dig 4/5`、`serve 3/4`、`attack 3/5`），Contact F1 = `0.657`。
    - Layer 3 动作分类（27 条陌生 SoCal 动作）：10× 触球人紧致裁剪 `R3D-18` 准确率跃升至 **`66.7%`**（Macro F1 = **`0.545`**，`serve 0.86 / pass 0.83 / set 0.57 / attack 0.46`），融合 `9m×18m` 球场骨骼 MLP 后 `block` 同步拉升至 **`0.57`**。
    - 完整 360 秒端到端：多模态融合 + 1-2-3 触球 Viterbi 序列解码刷新全项目纪录——**Event Macro F1 = `0.349`、`TP = 14/27（51.9%）`**（`set 0.55 / dig 0.47 / att 0.43 / ser 0.36 / rec 0.29`，50/50 融合下 `blo 0.44`）。
- **球员身份旁路流水线已合入 `main`**：已落地 `identity/{tracker,ocr,pipeline,review,review_ui.html}`（`yolo11s-pose.pt` + 固定机位 BoT-SORT + CIE-LAB 色度纯度与 OCR 号码跳变切分 + 可插拔 `RapidDet + PARSeq` 球衣 OCR + 防低置信与非花名册反超多帧门禁 + 同帧同号唯一性冲突降级）及零外部依赖本地复核窗口（`tools/review_identity.py`，支持 `mixed_track` 标注与批量确认）；跨比赛 7 回合人工核验（55 条已复核轨迹，未触碰 SoCal 独立验证集）自动确认精确率 **`100.0%`（34/34）**、覆盖率 **`79.1%`（34/43）**（Rangitoto 1080p 近端 16/16，覆盖率 `94.1%`）。
- **下一步**：(1) 用已落库的 `detect-contacts` 扫 2–3 场新/未标比赛直接喂给 `review-web` 补标 1 轮（+300–500 条精准对齐触球样本），把陌生球馆端到端 Event Macro F1 推上实用级 **`0.65–0.75+`**；(2) 将触球命中的 `player_bbox_xyxy` 接入 `identity/` 号码归属。
- **工作规则**：见 [AGENTS.md](AGENTS.md)；历史变更以 Git log 为准。

## 确认的技术路线（新主线）

```text
1080p 原视频（固定机位）
├─ Layer 1 通用视觉感知（强预训练，脱离场馆纹理）
│  ├─ [1A] 多帧排球轨迹追踪：TrackNetV3 / VballNet（解决 10px 高速模糊小球）
│  ├─ [1B] 球员检测 + 17 点 2D 骨骼 + 跟踪：YOLO-Pose + ByteTrack
│  └─ [1C] 轻量场地标定：每场开局点 4 个球场角点 → 单应性矩阵分半场与站位
├─ Layer 2 触球事件发现（替代整场滑窗）
│  └─ 球轨迹速度/方向拐点 + 球到球员手腕/躯干最近距离 → 精准定位触球时刻 t* 与触球球员 track_id*
├─ Layer 3 轻量局部动作分类器（6 类纯视觉，免疫球馆/灯光/球衣变化）
│  └─ 触球前后 ±0.5s 归一化 2D 骨骼序列 + 球相对运动矢量 → 轻量 1D-TCN / MLP
└─ Layer 4 回合状态机 + 身份归属 + 评估复核（复用现有资产）
   ├─ events.py 回合状态机（underhand_pass → receive/dig + auto_accepted/needs_review 分流）
   ├─ identity/ 多帧球衣号码聚合（仅对触球命中的 track_id）
   └─ 锁定 SoCal 金标准 + evaluate-events（tIoU / 总计数误差）+ review-web 网页复核器
```

## 已实现

- 内部七类动作数据契约：`background`、`serve`、`receive`、`set`、`attack`、`block`、`dig`；旧六类 checkpoint 继续兼容。
- CSV 标注清单校验，并强制按完整比赛隔离训练集和验证集。
- 独立验证来源绑定契约：冻结视频 SHA-256/元数据，并对清单与选择源执行显式内容隔离。
- 独立验证回合队列：基于确定性运动候选补齐整场覆盖、处理换边裁剪，并生成静音代理。
- 独立验证真值：以 prediction-blind 草稿逐回合记录动作与可见性，并原子锁定不可变 JSON/CSV 权威 bundle。
- OpenCV 视频元数据读取和固定帧数片段采样。
- 可训练的 R3D-18 基线，以及只用于冒烟测试的 Tiny3D 模型。
- 可选的 Ultralytics YOLO 预训练动作检测适配层，不复制外部项目源码。
- 外部模型标签归一化、逐窗口预测、混淆矩阵和人工复核 CSV。
- 基于 JSON 规格生成精简二次复核队列，并将带来源快照的人工确认结果安全应用到新清单。
- 比赛元数据保存美国队每局近端/远端的已确认有效比赛区间和对应半场裁剪。
- 训练集/验证集损失、逐类 Precision/Recall/F1 和混淆矩阵。
- 可复现 checkpoint，包含标签、预处理参数、指标和模型版本。
- 整场视频滑动窗口推理（单次顺序解码整段视频）、动作事件合并、JSON/CSV 导出。
- 锁定真值后的分段推理：按 rally/non_rally 覆盖和半场裁剪生成绝对时间窗口，并保留事件来源窗口索引。
- 独立验证评估：对可见动作执行确定性事件匹配，生成一秒窗口分类指标、覆盖率、可见性排除和混淆诊断报告。
- 分段推理对侧区间映射、裁剪、参数和解码异常统一 fail-closed 抛出验证错误；无裁剪的 non_rally 显式排除。
- SoCal 独立验证提供显式路径 CLI 门禁（`freeze-validation-video`、`prepare-validation-rallies`、`init/validate/lock/verify-validation-truth`、`verify-validation-isolation`、`evaluate-validation`、`verify-validation`）。评估结果以不可覆盖的五文件 bundle 写入 `outputs/validation/socal-cup-c2-baseline/`：`metrics.json`、`confusion_matrix.csv`、`predicted-events.json`、`predicted-events.csv` 和 `run-manifest.json`。
- 球员身份旁路流水线：检测/轨迹/号码数据契约（泛化支持 `target`/`usa`）、固定机位 BoT-SORT 姿态追踪与 CIE-LAB 色度纯度/OCR 跳变切分、可插拔 `RapidDet + PARSeq` 球衣 OCR 适配器、防低置信与非花名册反超多帧聚合门禁、同帧同号唯一性冲突降级、本地交互复核窗口（`tools/review_identity.py`，原子保存 `identity_reviews.json`），以及批量审计与事件旁路关联（`tools/run_identity_benchmark_batch.py`、`tools/audit_action_identity_join.py`）。

## SoCal Cup 独立验证（当前 Stage A）

已提交的 `data/validation/socal_cup_c2_video.json` 只是来源声明；运行时必须把下面固定的
视频路径和 `--video-root E:\Spike-Trace` 组合起来重新校验 SHA-256 与元数据。当前目标队是
`C2 Attack 17-1 Elite`，`match_id` 为 `socal-cup-final-2025`。第一轮固定使用
`runs\rangitoto-r3d18-bootstrap\best.pt`，它只能产生独立 `val` 报告，不能写回训练清单。

按下面九个命令顺序执行（每次输出目录都必须是新的空目录）：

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

在 `lock-validation-truth` 之前，下一项人工工作是逐个打开 prediction-blind 草稿的回合代理，
确认边界、我方半场和 C2 的全部动作；没有动作的回合必须明确写 `no_c2_action=true`。只能确认到
整秒时就填写整秒，不要用模型候选、裁判手势或比分推断被遮挡动作；遮挡、镜头外和不确定情况写入
可见性证据与备注。草稿尚未锁定时，程序不会加载 checkpoint，也不会生成 SoCal 预测。只有
`verify-validation-truth` 成功后才开始基线识别。

输出发布器会在构建和最终目录提交前重新计算源视频与 checkpoint 的 SHA-256；验证器还会检查
`metrics.json`、`run-manifest.json` 的规范 JSON 字节、全部 CSV 表头与 JSON 投影、五个文件的
哈希/字节数以及真值和源视频绑定。这样可以发现半写入、误改或来源漂移。该 bundle 目前是
自包含的一致性证据，不是数字签名：拥有写权限的人若同时改写内容和所有内部哈希，仍需要后续
引入外部签名或受信摘要才能抵抗恶意伪造。

验证绑定、队列、真值和结果文件的 `format_version` 必须是严格的 JSON 整数；锁定真值的兼容
CSV 固定使用 UTF-8 BOM，缺少 BOM 的文件会被拒绝。

完整的目录约束、提交边界和人工字段说明见 [data/validation/README.md](data/validation/README.md)。

## 环境安装

需要 Python 3.10 或更高版本。建议使用虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

如需评估外部 YOLO 动作权重，安装可选依赖：

```powershell
python -m pip install -e ".[pretrained]"
```

macOS 或 Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

需要运行 `tools/*.mjs` 工作簿或证据工具时，先安装带 `npm` 的 Node.js。全新检出中在运行下文任何裸 `node` 命令前，使用已验证的精确依赖版本进行本地 bootstrap；该命令只创建被忽略的 `node_modules/`，不需要新增 package manifest 或 lockfile：

```powershell
npm install --no-save --package-lock=false --ignore-scripts @oai/artifact-tool@2.8.52
```

程序会依次选择 CUDA、Apple MPS 或 CPU。使用预训练 R3D-18 时，torchvision 首次运行需要下载公开权重。

## 当前程序结构

README 必须随模块或目录变更同步更新。当前结构和职责如下：

```text
Spike-Trace/
├─ AGENTS.md                     # 仓库协作规则与安全边界
├─ .gitattributes                # 固定标注 CSV 与确定性审计 CSV 换行，保证跨设备字节稳定
├─ data/annotations/
│  ├─ *_annotations.csv          # 保留的首轮人工复核清单
│  ├─ *_second_review.json       # 二次复核请求规格
│  ├─ *_second_review_results.json # 可审计的人工确认结果与来源快照
│  ├─ *_annotations_second_reviewed.csv # 二次复核后的来源清单
│  ├─ *_expansion_batch_*.json # 完整回合穷举补标批次规格/结果
│  ├─ usa_germany_2024_expansion_batch_02_results.json # 第二批已应用结果与来源快照
│  ├─ *_annotations_expanded_batch_*.csv # 应用补标后的训练清单
│  ├─ usa_germany_2024_annotations_expanded_batch_02.csv # 当前 90 条训练清单
│  ├─ rangitoto_round_01/       # 已发布、不可覆盖的 v2 六文件结果目录
│  │  ├─ round-01-results.json  # 权威动作/结果/可见性/参与者记录与投影摘要
│  │  ├─ action_training_round_01.csv # 214 条训练投影
│  │  ├─ round-01-observations.csv # 90 条可审计观察记录
│  │  ├─ round-01-visibility-events.csv # 3 条持续时间可见性事件
│  │  ├─ round-01-action-participants.csv # 已确认参与者（当前为空）
│  │  └─ round-01-exports.manifest.json # 六文件清单和 SHA-256
│  └─ *_match.json               # 比赛信息、当前清单、复核状态与半场区间
├─ data/validation/
│  ├─ socal_cup_c2_video.json     # SoCal 源视频的固定路径、SHA-256 和元数据声明
│  ├─ socal_cup_c2_side_map.json  # 已确认的 SoCal 三局起止与 C2 半场映射（三局均 near）
│  ├─ socal_cup_c2_rally_queue.json # 整场 136 个比赛内运动候选队列
│  ├─ socal_cup_c2_gold_subset_queue.json # 早期运动候选分层 36 项队列
│  ├─ socal_cup_c2_truth-draft.json # 早期 36 项草稿
│  ├─ socal_cup_c2_gold_blocks_queue.json # 三局分层 6×1 分钟连续比赛金标准队列
│  ├─ socal_cup_c2_gold_blocks_truth-draft.json # 6 分钟连续比赛金标准真值草稿
│  └─ README.md                   # 独立验证九命令工作流与人工交接说明
├─ data/active-learning/
│  └─ rangitoto/
│     ├─ round-01-selection.json # 可复现的首轮 40 段选片规格
│     ├─ round-01-evidence-overrides.json # 哈希绑定的补充证据
│     └─ round-01-review-v2.json # 已合成的 v2 复核输入；视频和工作簿不入库
├─ docs/
│  ├─ data-platform/              # 数据平台与用户工作区设计
│  │  ├─ data-platform-design.md  # SQLite、文件资产、版本与 API 边界
│  │  ├─ import-export-contract.md # CSV/JSON 导入导出契约
│  │  └─ account-workspace-design.md # 账户与工作区页面数据契约
│  ├─ identity/
│  │  ├─ 2026-08-10-audit.md      # 号码归属相关仓库审计
│  │  ├─ 2026-08-10-design.md     # 检测、跟踪、号码与人工复核契约
│  │  ├─ 2026-09-05-mvp.md        # 身份运行时 MVP 与当前边界
│  │  └─ 2026-09-05-component-integration.md # 开源检测/跟踪/OCR 接入建议
│  └─ product/
│     └─ mvp-workflow-design.md   # 导入、复核、评估、统计和导出流程
├─ examples/                     # 标注格式示例
├─ outputs/expansion-batch-01/
│  └─ *_expansion_batch_01.xlsx  # 可跨设备填写并提交的完整回合补标工作簿
├─ outputs/expansion-batch-02/
│  └─ *_expansion_batch_02.xlsx  # 已填写并纳入版本控制的第二批完整回合补标工作簿
├─ outputs/rangitoto-r3d18-bootstrap-review/
│  ├─ merged_candidates.json     # format-2 自包含窗口证据；Task 5 重算后的最终 JSON
│  ├─ merged_candidates.csv      # 与最终 JSON 一致的候选便携表格
│  └─ rangitoto_action_review.xlsx # 由已验证 JSON 派生的全量审计工作簿；不要求逐行填写
├─ outputs/active-learning/rangitoto/
│  ├─ round-01/                 # 本地忽略的 40 段代理、manifest 和已完成的不可变 review.xlsx
│  └─ round-01-previews/        # 本地忽略的四页工作簿预览
├─ outputs/validation/
│  └─ socal-cup-c2-baseline/     # 本地生成、不可覆盖的五文件独立验证结果目录
├─ src/spiketrace/
│  ├─ active_learning_selection.py # 主动学习选片的稳定公共入口
│  ├─ active_learning_review.py  # 应用主动学习人工结论、硬负样本与累计清单
│  ├─ _active_learning_selection_contract.py # 选片 schema、时间与设置纯函数
│  ├─ _active_learning_selection_artifact.py # 来源信任链、制品校验与安全写入
│  ├─ _active_learning_review_contract.py # 冻结复核输入、字节校验与证据观察契约
│  ├─ _active_learning_review_observations.py # v2 观察对象组合、遮挡/镜头外事件合并与参与关系
│  ├─ _active_learning_review_projection.py # 训练投影、保护区间与限定硬负样本
│  ├─ _active_learning_review_outputs.py # v2 六文件结果渲染、验证和无覆盖发布
│  ├─ _active_learning_selector.py # 五桶候选生成与确定性编排
│  ├─ ball_pose.py               # 多帧排球追踪（VballNet/RAVEL-VB-013）、YOLO-Pose 抽取、轨迹融合与 .npz 缓存
│  ├─ cli.py                     # spiketrace 命令入口
│  ├─ clip_reviewer.py           # 零依赖本地网页切片复核器（HTTP Range + 1-7 快捷键）
│  ├─ contact_classifier.py      # 28 维 9m×18m 球+骨骼轻量分类器、1-2-3 回合 Viterbi 解码与状态机衔接
│  ├─ contacts.py                # 平滑球轨 + 去重力物理拐点 + 9m×18m 球场 + RAVEL Touch 触球发现器
│  ├─ court.py                   # 4 点 9m×18m 球场单应性标定、像素/米坐标投影与校验覆盖图
│  ├─ player_crop_classifier.py  # 10× 触球人紧致裁剪 R3D-18 视觉分类器与多模态概率融合
│  ├─ rally_truth_reviewer.py    # prediction-blind 36 回合真值网页标注器（实时写入 truth-draft.json）
│  ├─ constants.py               # 稳定动作标签（7 类语义 + 6 类纯视觉）与格式版本
│  ├─ domain.py                  # 标注、窗口、事件等数据对象
│  ├─ dual_crop_review.py         # 确定性双裁剪合并、自包含验证与 JSON/CSV 输出
│  ├─ errors.py                  # 可操作的命令行错误
│  ├─ events.py                  # 滑窗结果合并为动作事件
│  ├─ identity/                  # 球员检测、跟踪、号码聚合与事件身份适配
│  │  ├─ models.py               # 检测、轨迹、号码解析和身份分配数据契约
│  │  ├─ numbers.py              # 多帧 OCR 号码归一化与保守聚合
│  │  ├─ events.py               # 已确认美国队身份到 ActionEvent 的旁路关联
│  │  └─ __init__.py             # 身份层公开 API
│  ├─ inference.py               # R3D-18/Tiny3D 整场滑窗推理，复用单次顺序视频解码
│  ├─ validation_contract.py     # 源视频冻结、哈希、元数据和内容隔离门禁
│  ├─ validation_rallies.py      # prediction-blind 回合候选、整场覆盖、换边裁剪和静音代理
│  ├─ validation_truth.py        # 逐回合真值草稿、可见性证据和不可变 JSON/CSV 锁定
│  ├─ validation_inference.py    # 锁定真值分段推理、半场裁剪和绝对时间来源契约
│  ├─ validation_evaluation.py   # 事件匹配、一秒窗口、覆盖率和可见性指标
│  ├─ validation_outputs.py      # 五文件结果 bundle、哈希交叉校验和无覆盖发布
│  ├─ manifest.py                # 标注 CSV 加载、校验与摘要
│  ├─ metrics.py                 # 分类指标和混淆矩阵
│  ├─ ml.py                      # PyTorch 模型、设备和 checkpoint
│  ├─ outputs.py                 # 事件 JSON/CSV 输出
│  ├─ pretrained.py              # 外部 YOLO 适配、标签归一化与评估
│  ├─ review_batch.py            # 主动学习 40 段静音代理视频批次与 manifest 写出
│  ├─ review.py                  # 二次复核队列生成、结果校验与新清单写出
│  ├─ timecode.py                # 视频秒数与可读时间互转
│  ├─ training.py                # R3D-18/Tiny3D 训练与验证
│  └─ video.py                   # 视频检查、原画幅帧采样和片段采样
├─ tests/
│  ├─ fixtures/dual_crop_review/ # 四窗口 far/near inference JSON v2 字面 fixture
│  ├─ test_active_learning_selection.py # 主动学习选片制品契约与信任链测试
│  ├─ test_active_learning_review.py # 人工结论应用、硬负样本与双输出回滚测试
│  ├─ test_active_learning_review_contract.py # 冻结证据输入与严格观察契约测试
│  ├─ test_active_learning_review_observations.py # v2 观察组合、可见性合并与参与关系测试
│  ├─ test_active_learning_review_projection.py # 训练投影、保护区间与硬负样本边界测试
│  ├─ test_active_learning_review_outputs.py # v2 六文件发布、跨文件校验与无覆盖测试
│  ├─ test_ball_pose.py          # 多帧球轨融合、平滑分段、异常点剔除与 .npz 缓存测试
│  ├─ test_clip_reviewer.py      # 本地网页切片复核器 Range 流播、API 与断点续标测试
│  ├─ test_contact_classifier.py # 28 维球+骨骼特征不变性、Viterbi 1-2-3 序列解码、多模态融合与端到端预测测试
│  ├─ test_contacts.py           # 抛物线去重力防误报、触球拐点发现、场内半场过滤与 CLI 测试
│  ├─ test_court.py              # 4 点 9m×18m 球场单应性计算、像素/米往返投影与边界校验测试
│  ├─ test_player_crop_classifier.py # 10× 触球人紧致裁剪框、域消除数据增强与 R3D-18 存取/TTA 推理测试
│  ├─ test_rally_truth_reviewer.py # prediction-blind 36 回合真值网页标注与真值门禁测试
│  ├─ test_dual_crop_review.py   # 双裁剪合并、篡改拒绝、规模与 CLI 测试
│  ├─ test_outputs.py            # inference JSON v2 窗口成员索引输出测试
│  ├─ test_validation_contract.py # 验证源冻结、哈希和比赛隔离
│  ├─ test_validation_rallies.py # 回合候选、整场覆盖和换边映射
│  ├─ test_validation_truth.py   # prediction-blind 真值和锁定 CSV/JSON
│  ├─ test_validation_inference.py # 锁定真值后的分段推理来源
│  ├─ test_validation_evaluation.py # 事件/窗口指标和混淆诊断
│  ├─ test_validation_outputs.py # 五文件输出、哈希和原子发布
│  ├─ test_validation_cli.py    # 九个验证命令的参数与门禁
│  ├─ test_socal_validation_integration.py # SoCal 常量和合成端到端链路
│  ├─ test_review_batch.py       # 主动学习代理视频批次 manifest、原子写入与 CLI 测试
│  └─ ...                        # 其余不依赖真实视频或外部权重的单元测试
└─ tools/
   ├─ build_active_review_batch.mjs # 由选片 JSON 与代理 manifest 原子构建四页 40 段复核工作簿
   ├─ verify_active_review_batch.mjs # 验证短片、代理哈希、XLSX 投影、raw 公式和人工输入边界
   ├─ extract_active_review_results.mjs # v1 工作簿提取器，保留兼容但不用于已完成的本轮发布
   ├─ active_review_io.mjs # 冻结字节、SHA-256、安全路径和无覆盖 JSON 发布
   ├─ active_review_evidence_overrides.mjs # 严格校验哈希绑定的证据覆盖信封与引用
   ├─ active_review_workbook_semantics.mjs # 工作簿语义等价、修复审计和动作行规范化
   ├─ active_review_xlsx_formulas.mjs # 从同一 XLSX bytes 校验共享公式 OOXML
   ├─ compose_active_review_evidence.mjs # 将选择、不可变工作簿和覆盖证据确定性合成为 v2 输入
   ├─ test_active_review_batch.mjs # 合成 40 段工作簿、预览、篡改拒绝与回滚可执行测试
   ├─ test_active_review_evidence.mjs # Node 证据组合、篡改拒绝和真实工作簿验收测试
   ├─ test_active_review_shared_formulas.mjs # producer-shaped shared formula、raw 篡改与真实只读阶段测试
   ├─ build_rangitoto_review.mjs # 从已验证 format-2 JSON 构建四页复核工作簿和预览
   ├─ verify_rangitoto_review.mjs # 独立验证工作簿结构、行数、空白输入与公式
   ├─ test_rangitoto_review.mjs  # 四窗口 fixture 的可执行 XLSX 集成测试
   └─ ...                        # 冒烟数据和其他人工复核辅助工具
```

### 模块分工与协作

开发按专题拆分为动作模型、球员身份、统计与数据、前端产品四条线，通过版本化数据契约和产物路径交接，由主分支统一合并、回归验证并同步 README。

设计入口：

- [球员身份与号码归属设计](docs/identity/2026-08-10-design.md)
- [身份 MVP 与组件接入建议](docs/identity/2026-09-05-component-integration.md)
- [MVP 产品工作流](docs/product/mvp-workflow-design.md)
- [数据平台与工作区设计](docs/data-platform/README.md)

Rangitoto 首轮的证据分层迁移已经完成；权威输入、训练投影和六文件 bundle 均已发布。后续工作
不再修改该工作簿或运行 v1 提取，而是在独立比赛验证真值就绪后进行两阶段微调。

两阶段微调的训练模型固定从全新 Kinetics 权重开始；旧 bootstrap checkpoint 只用于同一
`val` 上的独立对照。训练清单中每个 `train`、`val` 或 `test` 行都必须有真实比赛级
`match_id`，并通过所有分区之间的比赛与视频内容防泄漏检查。微调还必须同时读取对应轮次的
results JSON，核对权威累计清单哈希和派生清单的逐行前缀，不能只凭轮次名称字符串声明数据来源。

下一阶段严格按以下顺序推进：

1. 完成未触及的整场比赛验证真值（独立 `val`，后续再保留第三场完整比赛作为 `test`）。
2. 运行高效的两阶段微调。
3. 在选定回合实现身份跟踪和人工号码确认（冲突时保持 `Unknown`），并通过 `src/spiketrace/identity/events.py` 与现有 `ActionEvent` 关联。
4. 加入本地浏览器界面、SQLite，以及用户复核、统计和导出工作流。

`data/annotations/*.csv` 固定使用 CRLF 换行；Python `csv` 写出的清单本身也采用这一格式。不要绕过 Git 属性手工转换这些文件的换行，否则用于基线和补标规格的 SHA-256 会变化。

动作模型采用两条可替换路径。自训练路径使用内部七类严格契约；外部 YOLO 保留上游六类能力契约：

```text
标注 CSV + 比赛视频
├─ 自训练路径：七类标注 -> R3D-18/Tiny3D -> 滑窗合并 -> events.json/events.csv
└─ 预训练路径：六类 YOLO -> 标签归一化 -> 严格七类/兼容六类指标 -> 复核 CSV
```

`receive` 仅表示我方直接接对方发球的第一次触球；`dig` 表示针对对方扣球、吊球等进攻的防守起球，不含拦网。对方直接出界且我方未触球时标为 `background`。复核层把被动送过网的非进攻触球保存为 `free_ball`；当前七类训练投影仅把直接可见的 `free_ball` 映射为 `background`，并在权威结果中保留原标签。它不计为 `attack`，是否失误由独立结果记录决定。

## 准备标注

标注格式参考 [示例清单](examples/annotations.example.csv)：

```csv
video_path,start_seconds,end_seconds,label,team_side,player_number,crop_x1,crop_y1,crop_x2,crop_y2,split
videos/match_001.mp4,12.40,14.10,serve,far,8,0,0,1280,430,train
videos/match_010.mp4,28.50,30.00,attack,near,12,0,170,1280,720,val
```

同一个视频不能同时出现在 `train`、`val` 或 `test` 中。先校验清单：

```powershell
spiketrace validate-manifest data\annotations.csv
spiketrace inspect-video data\videos\match_001.mp4
```

## 训练 R3D-18

```powershell
spiketrace train data\annotations.csv runs\r3d18-v01 `
  --model r3d18 `
  --model-version action-r3d18-v0.1 `
  --pretrained `
  --epochs 20 `
  --batch-size 4
```

训练目录会生成：

- `best.pt`：验证集 Macro F1 最好的权重。
- `latest.pt`：最后一个 epoch 的权重。
- `training_config.json`：训练配置和数据集摘要。
- `metrics.json`：每个 epoch 的完整评估结果。

默认情况下，训练清单必须同时包含 `train` 和 `val` 记录，`best.pt` 按验证集 Macro F1 选择。对于尚未拥有独立比赛验证集的明确 bootstrap 场景，可以显式加入 `--allow-train-only`；程序会跳过验证 loader 和验证 epoch，并按训练集 Macro F1 选择 `best.pt`。此时 `training_config.json` 和 `metrics.json` 会标记 `selection_split: "train"`、`generalization_metrics_available: false` 和 `allow_train_only: true`，每个 epoch 仅报告训练指标。

这条 `--allow-train-only` 路径只是当前 bootstrap 兼容行为；主动学习实现必须改为固定轮数或使用独立验证信号，不能把训练集 Macro F1 当作模型选择或泛化证据。

例如，当前 90 条已确认的美国队对德国队窗口全部正确保留在 `train` 分区，可先训练一个用于生成 Rangitoto 候选、供人工复核的 R3D-18 checkpoint：

```powershell
spiketrace train `
  data\annotations\usa_germany_2024_annotations_expanded_batch_02.csv `
  runs\rangitoto-r3d18-bootstrap `
  --model r3d18 `
  --model-version rangitoto-r3d18-bootstrap-v0.1 `
  --pretrained `
  --epochs 20 `
  --batch-size 4 `
  --allow-train-only
```

训练集指标不是独立准确率或泛化能力测量，不能作为模型成绩发布；这个 checkpoint 仅用于在 Rangitoto 视频中生成主动学习候选池。获得另一场完整比赛并建立独立 `val` 分区后，应恢复常规训练和验证流程。

## 评估预训练 YOLO 动作模型

本仓库只提供兼容层，不附带第三方模型权重。上游提供的 [Action detection 下载项](https://drive.google.com/file/d/1o-KpRVBbjrGbqlT8tOjFv91YS8LIJZw2/view) 实际是 ZIP 压缩包；从中提取 `action_detection/6_class/1/weights/best.pt` 为本地 `.pt` 权重后，可先在现有标注窗口上评估：

```powershell
spiketrace evaluate-pretrained `
  data\annotations\usa_germany_2024_annotations_expanded_batch_01.csv `
  checkpoints\volleyball-actions.pt `
  outputs\pretrained-usa-germany-expanded-batch-01 `
  --frames-per-window 6 `
  --confidence-threshold 0.25 `
  --device cpu
```

程序按清单中的时间和半场裁剪采样原始画幅，在每个窗口内选择置信度最高的有效动作。没有有效检测时输出 `background`。该 YOLO 权重不包含 `dig`，外部标签统一转换为：

| 外部 YOLO 标签 | Spike-Trace 标签 | 处理方式 |
| --- | --- | --- |
| `ball` | 无 | 忽略，不作为动作 |
| `serve` | `serve` | 保留 |
| `receive` | `receive` | 保留 |
| `set` | `set` | 保留 |
| `spike` | `attack` | 归一化 |
| `block` | `block` | 保留 |

输出目录包含：

- `pretrained_evaluation.json`：权重 SHA-256、依赖版本、模型标签、设置、逐类指标、混淆矩阵和逐条检测证据；同时包含严格七类 `metrics` 和将真值 `dig` 映射为 `receive` 的六类 `compatibility_metrics`。
- `pretrained_review.csv`：同时提供原始秒数和 `HH:MM:SS.ss` 可读时间，并保留置信度、`correct` 和检测框供人工播放复核。

复核时以 `start_time` 和 `end_time` 跳转视频，例如 `00:12:11.60` 表示视频开始后的 12 分 11.60 秒。`correct=False` 只表示 `expected_action` 与 `predicted_action` 不同，不代表人工标注一定错误；必须播放视频后再决定保留或修改标签。

人工复核表以“人工确认动作”非空作为已复核标志，不设置单独的审核状态；无法确定的片段直接在备注中说明。

`compatibility_metrics` 只衡量旧六类模型发现宽泛防守触球候选的能力，不能覆盖人工 `dig` 真值，也不能作为七类部署成绩。

当前 `evaluate-pretrained` 只评估清单里已经给出的时间窗，不会从整场比赛自动发现新动作。`infer` 虽能执行整场滑窗推理，但只接受 Spike-Trace 自训练 checkpoint，不能直接使用这份外部 YOLO 权重。Rangitoto 主动学习选择器曾从整场候选池确定首轮 40 个短回合，工作簿中的我方动作穷举已完成并发布为不可变的 v2 结果。

这一层参考 [volleyball_analytics](https://github.com/masouduut94/volleyball_analytics) 公布的动作类别，但直接通过 Ultralytics 加载权重，没有复制其 GPLv2 主仓库代码。其 ML 子仓库标注为 MIT，而下载权重和训练数据的授权范围仍需在重新分发前单独确认；Ultralytics 本身也有 AGPL-3.0/商业授权要求。外部项目公布的指标只能用于筛选候选模型，不能当作本项目在美国队视频上的准确率。

## 生成与应用二次复核

二次复核请求保存在可提交的 JSON 规格中，程序将其与首轮已复核标注合并为 UTF-8 BOM CSV：

```powershell
spiketrace prepare-review `
  data\annotations\usa_germany_2024_annotations.csv `
  data\annotations\usa_germany_2024_second_review.json `
  outputs\second-review\usa_germany_2024_second_review.csv
```

跨设备仅检查结构且本地没有原视频时，可加 `--allow-missing-videos`。当前规格包含原清单记录 `1, 19, 21, 22, 23, 27, 31, 32, 35, 39, 43, 46, 47, 53, 65, 66, 67`。CSV 保留来源、建议处理方式和 `HH:MM:SS.ss` 可读时间；人工确认动作、开始/结束时间和备注默认留空。人工确认动作非空即表示该行完成复核，不另设审核状态。

便于填写的临时 XLSX 视图、预览和视频通常保存在忽略的 `outputs/` 中，不提交 Git。完整回合补标工作簿是例外，会明确纳入版本控制，便于跨设备继续填写。填写后的人工动作非空即表示已确认；本场只能精确到秒级，因此结果文件将 `time_precision_seconds` 记录为 `1.0`，小数时间仍按原值保留，例如记录 21 的开始时间为 `3660.5` 秒。

人工结论规范化为可提交的 `*_second_review_results.json` 后，使用以下命令写出新的标注清单：

```powershell
spiketrace apply-review `
  data\annotations\usa_germany_2024_annotations.csv `
  data\annotations\usa_germany_2024_second_review.json `
  data\annotations\usa_germany_2024_second_review_results.json `
  data\annotations\usa_germany_2024_annotations_second_reviewed.csv
```

`prepare-review` 不允许输出覆盖来源清单或复核规格；`apply-review` 也不允许覆盖来源清单、复核规格或确认结果。应用时要求 17 条确认完整、唯一且按规格顺序排列，并逐条精确校验视频、原动作、原时间、分组、我方位置、号码、裁剪和原备注；CSV 行多出表头之外的单元格也会被拒绝。动作必须属于七类，时间必须为非负有限秒数且满足开始小于结束。普通操作原位更新并追加审计备注；`add_window` 保留来源行并把新窗口追加到末尾。

新清单先写入目标目录内的临时文件，重新加载验证成功后才原子替换正式输出；任何写入或验证错误都会保留已有输出。验证期间相对 `video_path` 始终按来源清单的视频根解释，因此输出可以放在其他目录；CSV 内的相对路径不会被改写，后续单独读取异目录输出时需通过 `--video-root` 指向原视频根。跨设备缺少原视频时可加 `--allow-missing-videos`。

本场保留 67 条首轮清单作为历史输入，提交 17 条机器可读确认结果，并生成 68 条二次复核清单。记录 46 的原 `set` 保留，同时新增一条 `attack`。

## 完整回合补标

新基线确认外部 YOLO 会漏掉大量正类，因此下一批不再从模型预测中挑选，而是完整播放指定回合，只补录当前清单缺少的美国队动作。第一批规格为 `data/annotations/usa_germany_2024_expansion_batch_01.json`，包含 6 段、共 70.6 秒，按补标优先级排列：

| 视频时间 | 美国队位置 | 选择原因 |
| --- | --- | --- |
| `01:55:40-01:55:54` | 近端 | 7 条现有窗口全是背景，但实际是含多次防守和转换的长回合 |
| `01:13:10-01:13:19.4` | 远端 | 多次往返中 `01:13:15-01:13:17` 的转换阶段未覆盖 |
| `01:00:56.8-01:01:03` | 远端 | 开头有举球式触球，随后还有拦防动作 |
| `00:06:10-00:06:18` | 远端 | 两个已有拦网之前存在处理球和攻防转换 |
| `00:21:58-00:22:08` | 远端 | 目前只有发球，需检查对方进攻后的拦防和二传 |
| `01:19:05-01:19:28` | 远端 | 后 9 秒包含发球、对方进攻和美国队防守转换 |

填写入口为 `outputs/expansion-batch-01/usa_germany_2024_expansion_batch_01.xlsx`，该文件会随仓库同步到其他设备。在“完整回合”页看完整段后把“人工确认完整回合”选为“是”；只把缺少的动作写入“新增动作”页，时间直接填视频播放器显示的 `HH:MM:SS`，允许只估到秒。已有动作保持不变，空白动作行会被忽略，工作簿不包含模型结果、`False` 或单独审核状态。

第一批已完成：6/6 个回合确认，动作页为空，但 R19 和 R06 在“完整回合”备注中记录了 8 个明确动作。结果文件 `data/annotations/usa_germany_2024_expansion_batch_01_results.json` 保留了工作簿 SHA-256、单元格位置、原始备注和来源快照；明确写着“没碰到球”的 attack 未加入，R11、R02、R14 各移除一条后出现的重复窗口，同时保留不可变的 68 条来源清单。

应用后的训练清单为 `data/annotations/usa_germany_2024_annotations_expanded_batch_01.csv`，共 73 条、64.7 秒：新增 `receive` 1、`set` 2、`attack` 1、`block` 3、`dig` 1，同时移除重复的 `block` 2 和 `dig` 1，净增 5 条。原 68 条二次复核清单保持不变，历史基线摘要保留在比赛元数据中；扩展清单仍全部属于同一场比赛的 `train`，不能当作独立验证集。

后续批次仍保留原工作簿路径和文件名：在“完整回合”页确认看完，在“新增动作”页填写动作和时间；若动作写在备注中，必须使用同样的绝对视频时间并明确标签，之后需由 Codex 或人工规范化，并把备注单元格作为来源单独记录。

## 整场视频推理

```powershell
spiketrace infer data\videos\match_020.mp4 runs\r3d18-v01\best.pt outputs\match_020 `
  --stride-seconds 0.4 `
  --confidence-threshold 0.6 `
  --crop 0,0,1280,430
```

`crop_x1` 至 `crop_y2` 用于只保留目标球队所在半场。四项全部留空表示使用完整画面；推理时使用相同的 `--crop`。完整比赛发生换边时，应按局次分别推理对应半场。

输出目录包含 `events.json` 和带 UTF-8 BOM 的 `events.csv`。`events.json` 使用格式版本
`2`：`windows` 为每个滑窗保存唯一、稠密的 `window_index`，每个事件通过非空且严格递增的
`source_window_indices` 明确引用自己的成员窗口。窗口区间为半开区间，采样合同固定为
`center-nearest-frame-v1`；双裁剪合并只接受这种 v2 显式成员关系，不会从动作和时间重建旧版成员。

两路 v2 推理完成后，可生成并独立验证确定性的双裁剪复核材料：

```powershell
.venv\Scripts\python.exe -m spiketrace build-dual-crop-review outputs\rangitoto-far\events.json `
  outputs\rangitoto-near\events.json outputs\rangitoto-r3d18-bootstrap-review `
  --repo-root .
.venv\Scripts\python.exe -m spiketrace verify-dual-crop-review `
  outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json `
  --csv outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.csv
node tools\build_rangitoto_review.mjs `
  outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json `
  outputs\rangitoto-r3d18-bootstrap-review\rangitoto_action_review.xlsx `
  outputs\.rangitoto-review-build\previews
node tools\verify_rangitoto_review.mjs `
  outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json `
  outputs\rangitoto-r3d18-bootstrap-review\rangitoto_action_review.xlsx
```

构建结果嵌入规范化后的 far/near 输入、来源文件 SHA-256 和规范化 payload SHA-256；验证命令
只依赖合并 JSON 即可重算候选、分组、主来源和可选 CSV。来源文件 SHA-256 仅作为 provenance
保留，自包含验证器不会在没有原输入文件时声称重新验证该字节哈希。完整推理仍需要本地视频
和 checkpoint；合并 JSON 的自包含审计不需要它们。format-2 JSON 保存完整窗口证据，XLSX
只保存由该 JSON 派生的人工复核行，不复制全量窗口表。

### 视觉降维、回合状态机、事件级评估与极简切片复核器

为降低 `receive`/`dig` 视觉混淆并减少人工复核量，新增以下兼容链路（旧七类标注与旧 checkpoint 全部继续可用）：

```powershell
# 1. 可选 6 类纯视觉训练（将 receive/dig 投影为 underhand_pass，不改原 CSV）
spiketrace train data\annotations.csv runs\r3d18-visual --model r3d18 --pretrained --visual-labels

# 2. 整场推理默认开启排球回合状态机（还原 receive/dig，并按置信度与语法分流 auto_accepted / needs_review）
spiketrace infer data\videos\match_020.mp4 runs\r3d18-visual\best.pt outputs\match_020 `
  --auto-accept-confidence 0.80 --rally-gap-seconds 5.0 `
  --review-queue-output outputs\match_020\review_queue.json

# 3. 通用事件级 tIoU（>=0.5）与单场逐类总计数误差评估
spiketrace evaluate-events outputs\match_020\events.json data\annotations_val.csv --tiou-threshold 0.5

# 4. 启动极简本地网页切片复核器（自动循环播放事件前后 1.5s，数字键 1-7 一键确认落盘）
spiketrace review-web outputs\match_020\events.json --video data\videos\match_020.mp4

# 5. 启动 prediction-blind 36 回合真值网页标注器（用于建立独立 val 金标准，无模型预测）
spiketrace review-truth-web data\validation\socal_cup_c2_truth-draft.json `
  --queue data\validation\socal_cup_c2_gold_subset_queue.json `
  --video "data\SoCal Cup Final_ MVVC 17 Red vs C2 Attack 17-1, 06_15_2025 [9ESOXojmAGI].mp4"
```

## 冒烟测试

以下命令生成纯人工图形视频，用来验证程序链路。它不能衡量真实排球识别能力：

```powershell
python tools\generate_smoke_dataset.py data\smoke
spiketrace train data\smoke\annotations.csv runs\smoke `
  --model tiny3d --model-version smoke-tiny3d-v0 `
  --epochs 1 --batch-size 6 --num-frames 4 --image-size 32 `
  --window-seconds 1 --device cpu
spiketrace infer data\smoke\val_01.avi runs\smoke\best.pt outputs\smoke `
  --stride-seconds 0.5 --confidence-threshold 0 --device cpu
```

运行单元测试：

```powershell
python -m unittest discover -s tests -v
```

## 当前真实视频试验

首个真实视频样本为 2024 奥运会美国队对德国队的完整比赛。当前约定：

- 我方球队：美国队（USA），本场穿深蓝色球衣。
- 视频规格：1280x720、30 FPS、约 2 小时 8 分钟。
- 首个试标注区间：`728.0-735.0` 秒，美国队位于远端半场。
- 远端裁剪：`0,0,1280,430`；近端建议裁剪：`0,170,1280,720`。
- 67 个候选窗口的首轮人工复核清单继续保留；17 条二次复核及两批完整回合补标均已应用，
  当前训练清单为 90 条，比赛状态为 `expansion_batch_02_applied`。
- 当前训练清单分布为：`attack` 8、`background` 39、`block` 12、`dig` 6、`receive` 6、
  `serve` 11、`set` 8，总窗口时长 `80.9` 秒，全部属于 `train`。
- 二次复核原位更新 16 条，并从记录 46 追加 1 条 `attack`；记录 21 的 `3660.5`
  秒小数边界和全部人工备注均保留。
- 第一批完整回合已确认 6/6 段，应用 8 个新增动作并移除 3 个重复窗口；结果 JSON 保留
  工作簿哈希、单元格来源、原始备注、删除与保留记录快照。动作页为空的事实也已记录，
  不能把这批结果误解为模型自动标注。
- 第二批完整回合已确认 6/6 段，动作页为空；从“完整回合”备注规范化新增 17 个美国队动作。
  `B02-R05` 的 `background`（对手失误）只保留为忽略备注，未新增美国队动作；`B02-R04` 同秒
  `set`/快攻经原视频 0.1 秒密集抽帧细化为 `5655.9-5656.5` 和 `5656.6-5657.2`，不重叠。

比赛元数据的 `usa_side_segments` 现保存以下已确认的主动比赛区间：

| 局次/阶段 | 视频时间 | 秒数 | 美国队位置 | 裁剪 |
| --- | --- | ---: | --- | --- |
| 第 1 局 | `00:01:14-00:25:04` | `74-1504` | 远端 `far` | `0,0,1280,430` |
| 第 2 局 | `00:28:44-00:51:24` | `1724-3084` | 近端 `near` | `0,170,1280,720` |
| 第 3 局 | `00:55:23-01:19:36` | `3323-4776` | 远端 `far` | `0,0,1280,430` |
| 第 4 局 | `01:23:34-01:48:03` | `5014-6483` | 近端 `near` | `0,170,1280,720` |
| 第 5 局换边前 | `01:51:51-01:58:31` | `6711-7111` | 近端 `near` | `0,170,1280,720` |
| 第 5 局换边后 | `01:59:54-02:07:55` | `7194-7675` | 远端 `far` | `0,0,1280,430` |

这些值来自关键边界抽帧视觉检查，并由用户于 2026-08-09 确认；精度为 1 秒，
可作为后续标注和扫描的工作区间，但不能当作正式裁判记录。
每段有唯一 `segment_id`；第 5 局用 `set_5_pre_switch` 和 `set_5_post_switch` 明确区分换边前后。
边界语义为 `inclusive_candidate`，并记录 `boundary_tolerance_seconds: 1.0`；下游生成滑窗时应
在边界两侧保留这 1 秒余量，再按实际动作窗口裁切。
它们只描述含有效回合的比赛范围；局间和第 5 局换边空档会保留为空白，不应自动套用前一段
裁剪，局内暂停仍属于该局范围。现有 20 个复核区间均被同侧区间唯一覆盖；这些段已确认，
后续整场扫描可以直接按它们过滤。

同一局内可以固定我方半场裁剪；第 5 局中途换边后必须切换裁剪。训练与验证必须使用
不同的完整比赛，不能把本场不同局拆到不同数据集分区。

### Rangitoto 双裁剪候选池与主动学习

已按 `center-nearest-frame-v1` 完成一次全场双裁剪重算。远端裁剪为 `0,0,1920,645`，近端
裁剪为 `0,255,1920,1080`；两路均为 format-2 显式 `source_window_indices` 输入，各有
`16,448` 个稠密窗口。视频为 1920x1080、30 FPS、197,384 帧，SHA-256
`0102bf5de66a86677581155d1d2e723621a2a45d5c74b0757a8a256387204fbf`；checkpoint SHA-256
为 `bf88fb015ab61d68e49e499abff91693e94005bba777269bf573cf96d25f8200`。

- far：1,483 个来源事件，`attack` 912、`set` 563、`block` 4、`serve` 2、`dig` 1、`receive` 1；
  `events.json` SHA-256 为 `c43ba9b2eb4d065239e0158265d8362f18c7a93435a3c6846b7d70b5dfee3bcd`。
- near：2,799 个来源事件，`attack` 1,324、`set` 1,102、`serve` 364、`receive` 7、`dig` 2；
  `events.json` SHA-256 为 `0cecbe15f9ec2aa04d3eacb133bd1f5231855556977cfc9118fd90e96b07f92d`。
- 合并结果：4,282 个来源候选、2,942 个复核候选、1,340 条 duplicate links（823 组）、
  1,488 条 conflict links（495 组）；预测动作分布为 `attack` 1,202、`set` 1,361、`serve` 364、
  `receive` 8、`block` 4、`dig` 3。合并 JSON/CSV SHA-256 分别为
  `e79aba6e5eb3a1075819a290144198b7e393fceed94313cdf9fc171378a76e7e` /
  `96130e7f0c4ec2ba2e7ddd697ef7df9a98fd79c35557ae4e3782f35d6f2291d4`；最终 XLSX SHA-256 为
  `19b899cab6d963daf266b1fe1a966a518c48d7c74bb86ee247cfca39e2d7c725`。

这 2,942 条是低阈值全场扫描形成的审计候选池，不是 2,942 条人工待办。823 个重复组、
495 个冲突组以及大量相邻滑窗会反复指向同一段比赛；候选置信度中位数为 `0.2929`，只有
2 条达到 `0.5`。最终 JSON、CSV 和 XLSX 继续作为完整证据保留，但不要求填写全量工作簿。

已确认采用按短回合的主动学习策略：
每轮自动选择 40 个 5 至 30 秒短片（默认、优先长度为 15 秒），优先覆盖跨视角冲突、`receive` / `block` / `dig`
少数候选、高置信度硬负、随机候选和双方均无候选的时间块。人工一次播放并穷举片段内全部
我方动作，输入片段内相对秒数；系统再换算为原视频时间并生成累计训练清单。首轮不要求用户
处理未被短片覆盖的其他候选，也不以清空历史候选为训练目标。

### Rangitoto 首轮主动学习复核交接

`data/active-learning/rangitoto/round-01-selection.json`、不可变工作簿、
`round-01-evidence-overrides.json` 和 `round-01-review-v2.json` 已经组成可审计的真实输入。
首轮 40 段共 83 条人工记录已经处理完成；工作簿 SHA-256 为
`3b3baa474bf5d20e24a2e979b389e5d1b6df755b3c8516c993d8cc719b53535b`，保持只读，
不需要再填写 `review.xlsx`，也不需要运行 v1 `extract_active_review_results.mjs`。

发布目录 `data/annotations/rangitoto_round_01/` 是不可覆盖的六文件 bundle。权威
`round-01-results.json` 的 `result_set_id` 为
`YTDown.com_YouTube_Rangitoto-vs-Taka-National-Final-Sets-1-_Media_k3PdQgm2jVs_001_1080p-round-01/result-a4d2b22c9150afb7`，
内容 SHA-256 为 `6dd0b1ab2dae0481fbdb55a2c7afd1c9937024cf13a0143d0e8cd5877dc7182f`。
它记录 86 条动作观察、4 条结果观察、1 条连续遮挡、2 条镜头外事件、3 个受影响动作和 0 条已确认参与者；
训练投影含 60 条正样本、60 条生成的背景和 214 行。

| 文件 | 数据行 | SHA-256 |
| --- | ---: | --- |
| `round-01-results.json` | — | `d60bb415d64d5f9a466fc0e2a8aeab66bff11decd669fac068acabfe8d35cece` |
| `action_training_round_01.csv` | 214 | `2c0ff1900c74622cf99f07527b66fc48b6e18f0462f393234624cd9719012ac6` |
| `round-01-observations.csv` | 90 | `06b26c03c36af9359ca647c109d637edba95c34656c2ae8b97850c8a7647f206` |
| `round-01-visibility-events.csv` | 3 | `6aed06ddb67f3e35c74ac08cb130b09e393bcae996fd5d927b60bffe4b6f9cbd` |
| `round-01-action-participants.csv` | 0 | `97e1b6dd737e1bcdacf6b985503e7933ff7d389f310d470c1706d463be7086bc` |
| `round-01-exports.manifest.json` | — | `af17ed6f5358d01633d90c003f8127d50a0a60a72fd57d6c6f09e849c2f2a0d4` |

### 证据语义与兼容性

- `free_ball` 是动作值，不是新栏目，也不会自动判为错误；它在权威观察中保持 `free_ball`，仅投影为训练 `background`。
- 动作证据和结果证据彼此独立；连续遮挡与镜头外分别导出为有持续时间的事件。保护区间阻止它们被误采为假阴性。
- `action_participants` 是实际参与者的多对多关系；身份尚未确认时输出为空。只有恰好一名参与者已确认时才投影到兼容的 `player_number`；无效拦网只属于实际参与者，不能凭动作标签归属。
- 四个 Python v2 模块分别负责来源/谱系契约、观察合成、训练投影和六文件发布；Node 的 `active_review_io`、覆盖证据、工作簿语义、公式校验与 composer 工具及其测试共同保护输入链路。
- 旧 `apply-active-review` 和 v1 提取工具继续保留兼容性；新发布必须使用单一输出目录的 v2 命令。

以下命令展示已完成的合成、发布和只读验证。实际的固定目录已经存在，不能再次应用到同一路径；重建时必须使用全新的空目录。

```powershell
node tools\compose_active_review_evidence.mjs data\active-learning\rangitoto\round-01-selection.json outputs\active-learning\rangitoto\round-01\review.xlsx data\active-learning\rangitoto\round-01-evidence-overrides.json data\active-learning\rangitoto\round-01-review-v2.json
.venv\Scripts\python.exe -m spiketrace apply-active-review-v2 data\annotations\usa_germany_2024_annotations_expanded_batch_02.csv data\active-learning\rangitoto\round-01-selection.json data\active-learning\rangitoto\round-01-review-v2.json data\annotations\rangitoto_round_01 --repo-root . --legacy-base-match-id usa-germany-2024-olympics --review-match-id rangitoto-taka-national-final --allow-missing-videos
.venv\Scripts\python.exe -m spiketrace verify-active-review-bundle data\annotations\rangitoto_round_01 --repo-root .
```

上面的发布命令未显式传入 `--video-root`，因此有效训练视频根默认为基础清单所在的 `data/annotations`；这个根会写入权威 JSON 的 `video_root_audit`，训练该投影时也应向清单加载器传入同一个 `--video-root data/annotations`。若发布时显式指定其他 `--video-root`，后续训练必须沿用该根；带 `--repo-root .` 的 bundle 验证会重新解析审计根和 `training_video_path`，并要求它们精确指向权威来源视频。

如需从零重建历史主动学习选择证据（不是本轮用户操作，也不能覆盖已经发布的结果），v1 兼容的选片入口仍如下。历史代理短片无音频，人工记录使用片段内相对秒数：

```powershell
spiketrace select-review-batch outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json outputs\active-learning\rangitoto\round-01-selection-rebuild.json --repo-root .
```

这 40 段是为训练补样而偏置选择的主动学习样本，不是准确率测试。只要 Rangitoto 标注加入
训练，Rangitoto 就不能继续作为独立 `val` 或 `test`；Precision、Recall、Macro F1 和混淆
矩阵必须在一场从未用于训练或选样的完整比赛上测量。

重算、合并与工作簿验证命令如下：

```powershell
.venv\Scripts\spiketrace.exe infer data\YTDown.com_YouTube_Rangitoto-vs-Taka-National-Final-Sets-1-_Media_k3PdQgm2jVs_001_1080p.mp4 runs\rangitoto-r3d18-bootstrap\best.pt outputs\rangitoto-r3d18-bootstrap-center-nearest-v1\far --stride-seconds 0.4 --confidence-threshold 0.2 --batch-size 8 --device cuda --crop 0,0,1920,645
.venv\Scripts\spiketrace.exe infer data\YTDown.com_YouTube_Rangitoto-vs-Taka-National-Final-Sets-1-_Media_k3PdQgm2jVs_001_1080p.mp4 runs\rangitoto-r3d18-bootstrap\best.pt outputs\rangitoto-r3d18-bootstrap-center-nearest-v1\near --stride-seconds 0.4 --confidence-threshold 0.2 --batch-size 8 --device cuda --crop 0,255,1920,1080
.venv\Scripts\spiketrace.exe build-dual-crop-review outputs\rangitoto-r3d18-bootstrap-center-nearest-v1\far\events.json outputs\rangitoto-r3d18-bootstrap-center-nearest-v1\near\events.json outputs\rangitoto-r3d18-bootstrap-review --repo-root .
.venv\Scripts\spiketrace.exe verify-dual-crop-review outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json --csv outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.csv
node tools\build_rangitoto_review.mjs outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json outputs\rangitoto-r3d18-bootstrap-review\rangitoto_action_review.xlsx outputs\.rangitoto-review-build\previews
node tools\verify_rangitoto_review.mjs outputs\rangitoto-r3d18-bootstrap-review\merged_candidates.json outputs\rangitoto-r3d18-bootstrap-review\rangitoto_action_review.xlsx
```

本轮人工只编辑了工作簿的五个黄色列：`人工确认动作`、`人工开始时间`、`人工结束时间`、`人工侧别`
和 `备注`。`人工确认动作` 非空即代表已复核；没有额外状态列、勾选框或完成列。人工开始/结束
时间是整数秒，可读时间码只是只读显示文本。`receive` 仅指
接对方发球，`dig` 仅指对方进攻后的防守起球；`far` / `near` 是视觉裁剪位置，不代表球队。

该 bootstrap checkpoint 只用美国队对德国队同一场比赛的 90 个训练窗口训练。Rangitoto
预测明显集中在 `set`/`attack`，现阶段只能用于发现候选，不能声明泛化准确率。候选复核只能
估计 Precision；必须额外穷举模型没有报动作的时间块才能发现漏报。如果主动学习标签加入训练，
Rangitoto 就不能继续作为独立 `val` 或 `test`；可信的 Precision、Recall、Macro F1 和逐类
混淆矩阵必须来自另一场从未参与训练和选样的完整比赛。

### 预训练权重兼容性基线

2026-08-09 已在第一批 73 条扩展清单上重跑上游六类 YOLO 权重；68 条二次复核清单的结果保留为直接对比基线：

- 权重 SHA-256：`bfd7f2354ff15c91839cbe987a069d5f04b2311d296989487c87fb04bddef109`。
- 环境：PyTorch `2.13.0+cpu`、Ultralytics `8.4.115`、CPU、每窗口 6 帧。
- 使用当前清单、美国队半场裁剪和阈值 `0.25`：严格七类 Accuracy `0.630137`
  （46/73），Macro F1 `0.344159`；六类兼容 Macro F1 `0.366886`。
- 逐类 Recall：`background` 94.9%、`serve` 22.2%、`receive` 50.0%、`set` 25.0%、
  `attack` 0%、`block` 40.0%、`dig` 0%。
- 最大错分组为 `serve -> background` 7 条、`block -> background` 3 条、
  `block -> set` 3 条。
- 和 68 条结果相比，共同 65 个窗口的预测没有变化；去重移除的 3 条中有 1 条预测正确，
  新增 8 条中也只有 1 条预测正确，因此正确数保持 46，Accuracy 下降 `0.046334`。

68 条基线 Accuracy `0.676471`、Macro F1 `0.353654` 和 67 条首轮历史结果仍保留；73 条结果的下降来自清单去重和新增困难正类，不能当作模型代码回归。该外部预训练 YOLO 基线只对应第一批 73 条清单，第二批当前 90 条清单尚未重跑，不能混称。全部数据仍来自同一场比赛，因此这只是零样本兼容性检查，不是正式模型成绩。完整评估和逐窗 CSV 保存在本地忽略目录 `outputs/pretrained-usa-germany-expanded-batch-01/`；可复现参数、产物哈希、当前指标、68 条历史摘要和差异保存在比赛元数据的 `pretrained_baseline` 中。

### 第二批完整回合补标（已应用）

六段美国队半场边界已确认，第二批从每段各选一个新的完整回合，合计 6 段、85 秒，
每段预留 8 个动作槽位；区间均避开其来源的第一批 73 条清单窗口：

| 批次编号 | 来源段 | 视频时间 | 美国队位置 |
| --- | --- | --- | --- |
| `B02-R01` | `set_1` | `00:13:57-00:14:06` | 远端 `far` |
| `B02-R02` | `set_2` | `00:39:35-00:39:47` | 近端 `near` |
| `B02-R03` | `set_3` | `01:10:09-01:10:22` | 远端 `far` |
| `B02-R04` | `set_4` | `01:34:10-01:34:29` | 近端 `near` |
| `B02-R05` | `set_5_pre_switch` | `01:52:56-01:53:14` | 近端 `near` |
| `B02-R06` | `set_5_post_switch` | `02:02:58-02:03:12` | 远端 `far` |

第二批于 2026-08-10 应用：6/6 个完整回合均已确认。规格为
`data/annotations/usa_germany_2024_expansion_batch_02.json`；已填写并纳入版本控制的工作簿为
`outputs/expansion-batch-02/usa_germany_2024_expansion_batch_02.xlsx`，SHA-256 为
`6054c3abc54d8ac1dda7cdfec0a8297501e6aee63c2239d4966b962529180a58`。其来源第一批清单
`usa_germany_2024_annotations_expanded_batch_01.csv` 的 SHA-256 为
`2ad5ce8d46e5f065c76d82d641f0fb824f5e8da9457df7bde5466d110cc12981`。

“新增动作”页为空，17 个美国队动作均从“完整回合”备注规范化；`B02-R05` 的 `background`
（对手失误）仅作为忽略备注，不新增美国队动作。`B02-R04` 同秒的 `set`/快攻经原视频
0.1 秒密集抽帧细化为 `set 5655.9-5656.5`、`attack 5656.6-5657.2`，两个窗口不重叠。

结果为 `data/annotations/usa_germany_2024_expansion_batch_02_results.json`，输出清单为
`data/annotations/usa_germany_2024_annotations_expanded_batch_02.csv`，其 SHA-256 为
`17fab8ffa9bf6d77c896491aa7da7e15920679ff9bda8cbb207259e89815ef2d`。当前清单共 90 条、
80.9 秒：`attack` 8、`background` 39、`block` 12、`dig` 6、`receive` 6、`serve` 11、`set` 8，
全部属于 `train`；原 73 条第一批清单保持不变。

## 当前限制

现有 bootstrap checkpoint 仍只由美国队对德国队的 90 个窗口训练；已发布的 Rangitoto 安全训练投影
将当前可训练清单扩展为 214 行，但尚未进行两阶段微调，也没有独立 `val`，因此没有可用于生产的模型权重。
Rangitoto 第二场完整比赛的 `center-nearest-frame-v1` 双裁剪 format-2 复核材料、首轮 40 段
确定性选择、本地代理和 83 条人工记录已经完成：候选池共有 2,942 个候选、4,282 个来源候选、
823 个 duplicate groups 和 495 个 conflict groups。证据分层迁移已经发布，安全保留了
遮挡、镜头外、推断结果、`free_ball` 与多人参与关系；用户不需要继续填写工作簿。在独立
比赛真值建立前，不能把候选数或主动学习批次成绩当作准确率或泛化结果。代码已经跑通
自训练工程链路、外部 YOLO 权重评估、整场顺序推理和可审计双裁剪合并。旧 90 行 bootstrap 清单以
39 个 `background` 为主；尽管 214 行投影已增加训练素材，`set`、`attack`、`receive` 和 `dig`
仍需要独立验证真值与两阶段微调后才能判断是否足够。当前外部 YOLO 只能给已有窗口提供
预测证据，不能自动扫描整场，也不能完成美国队过滤、球衣号码归属、发球成功率、得分
结果、一传到位率或上场时间。继续添加同场训练窗口只能增加训练素材，无法证明模型泛化精度；
完成一至三轮主动学习并建立独立 `val` 或 `test` 真值后，再根据逐类指标决定是否继续微调动作模型。
号码归属、产品前端、账户和数据库实现继续暂停，直到动作模型闭环形成可验证基线。
