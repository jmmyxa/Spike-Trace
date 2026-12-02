# Spike-Trace 当前进度与执行计划

更新时间：2026-12-03

本文是项目当前状态的简明入口。它描述已完成内容、尚未完成的验证，以及后续独立会话的任务边界。

## 当前进度

### 已完成

- 动作模型 MVP 已形成闭环：视频读取、固定窗口采样、R3D-18/Tiny3D 训练、整场滑窗推理、动作事件合并、JSON/CSV 导出。
- 动作标签已固定为 `background`、`serve`、`receive`、`set`、`attack`、`block`、`dig`。
- 美国队对德国队已有 90 条人工确认训练窗口，全部属于 `train`；训练集指标不能作为独立准确率。
- Rangitoto 首轮主动学习和证据复核材料已完成，原始复核材料保持不可覆盖。
- 球员身份 MVP 已加入：检测/轨迹/号码/身份分配数据契约、多帧号码聚合，以及仅把已确认美国队身份关联到动作事件。
- SoCal 独立验证工作流、Rangitoto 首轮 40 段主动学习 v2 结果（214 行训练投影）与项目治理/推送技能已从 `codex/rangitoto-active-learning-round-01`（`de35434`）和 `codex/rangitoto-review`（`af5f25e`）合并入 `main`（`de9abb7`），并修复 `identity` 模块 6 处 Ruff 静态检查警告（`a055545`）。

### 尚未完成

- 尚未完成 SoCal 的 C2 半场映射、完整回合队列和人工真值锁定。
- 尚未在锁定真值前运行 SoCal 模型识别；因此目前没有可信的独立比赛精度结果。
- 身份 MVP 还没有接入实际人体检测器、跟踪器或 OCR 权重。
- 得分来源、发球成功率、一传等级、上场时间等统计规则尚未接入正式统计引擎。
- SQLite、用户工作区、网页复核界面和正式导出工作流尚未实现。

## 接下来执行顺序

1. 完成 SoCal 侧别映射和 prediction-blind 真值，逐回合确认 C2 动作或明确无动作。
2. 锁定并验证 SoCal 真值后，运行第一个独立 `val` 基线，记录窗口级和事件级指标。
3. 在少量已确认回合上接入球员检测、短期跟踪和人工号码确认，冲突时保持 `Unknown`。
4. 建立事件结果层，区分动作、得分来源、失误、回合结果和遮挡证据。
5. 根据已复核事件计算球员统计，再设计 SQLite 存储和导出契约。
6. 最后实现导入、复核、分析、统计和导出工作台。

## 独立会话任务

### 主控与集成会话

- 维护整体路线、跨模块契约、README 和本状态文档。
- 合并各会话分支，运行回归测试并发布版本。
- 不在主控会话中临时改变动作标签或统计口径。

### 动作模型会话

- 负责标注清单、主动学习、训练、推理、事件合并和模型评估。
- 只输出动作事件与推理证据，不判断球队或球衣号码。
- 当前第一任务：完成 SoCal 真值准备并建立独立基线。

### 球员身份会话

- 负责球员检测、跨帧跟踪、球队判断、号码 OCR 和身份复核。
- 只产生 `IdentityAssignment`；遮挡、背身、冲突和不可读号码必须保留为 `Unknown` 或待复核。
- 不修改原始动作标签、时间窗和动作置信度。

### 统计与数据会话

- 负责得分来源、发球成功率、接发质量、上场时间和遮挡统计的口径与计算。
- 负责 SQLite、版本审计、原始预测/人工确认分层及 CSV/JSON/XLSX 导出。
- 只消费已确认或明确标记状态的事件，不把模型候选直接当成正式统计。

### 前端产品会话

- 负责视频导入、回合复核、真值锁定、分析任务、球员统计和导出页面。
- 通过应用服务/API 使用数据，不直接修改模型文件或 SQLite 表。
- 首版优先做本地浏览器工作台，不先做账号和多人协作。

## 协作规则

- 每个独立会话使用自己的分支或工作树，避免共享工作目录互相覆盖。
- 会话之间只通过版本化 JSON/CSV、类型契约、API 和产物路径交接。
- 任何新模块都要同步更新 `README.md` 和本文件。
- 未经过独立比赛验证的训练集指标，不得写成模型准确率或产品承诺。
- 真值锁定前不得加载 checkpoint、生成预测或使用模型候选辅助人工判断。

## 会话记录

### 2026-09-06：推送技能与独立会话协作

- 已新增项目级 `AGENTS.md`、可复用 `.agents/skills/push-project-status/`，并在 README 登记入口。
- 已明确主控会话、动作模型、球员身份、统计与数据、前端产品五类职责；旧 Agent Lane 注册表和日志不再使用。
- 技能验证：`quick_validate.py` 通过，技能正文 455 词；身份测试 `6/6` 通过；全包 `compileall` 和 `git diff --check` 通过。
- 当前状态：本次文档和技能改动尚待提交、推送和远程 ref 核验。
- 下一步：选择性提交本次文件，推送到当前上游分支，核验远端后补记最终同步结果。

### 2026-09-06：最终同步

- 技能与项目规则已提交为 `74bb19f`，并推送到 `origin/codex/rangitoto-review`。
- 本地 HEAD 与 GitHub 远程 ref 已核验一致；未使用强制推送。
- 本机技能副本已安装到 `C:\Users\Fakelove\.codex\skills\push-project-status`。
- 后续每次会话结束时，先更新本文件，再按该技能选择性提交、推送和核验。

### 2026-09-06：推送技能通用化

- 当前进度：已将 `.agents/skills/push-project-status/` 改为跨项目技能，不再依赖 Spike-Trace 的目录、日志名或 GitHub；新增项目根目录/VCS/状态日志探测、非 Git local-only 降级、用户暂存隔离、远端 ref 核验和二次状态提交规则。README 已注明可复制到其他项目；个人副本已同步到 `C:\Users\Fakelove\.codex\skills\push-project-status\`。
- 实际验证：`quick_validate.py`（项目 `.venv`、UTF-8 模式）通过；技能正文 499 词；独立 GREEN 压力场景覆盖 Git+remote、无 remote、非 Git/多状态文件、超时或 non-fast-forward，均确认不得猜路径、混入用户暂存或无证据声称同步；`git diff --check` 通过，仅有换行格式提示。未重跑产品代码测试，本轮仅修改文档和技能。
- 同步进度：本轮四个文件已提交为 `ff68d53` 并推送到 `origin/codex/rangitoto-review`；`git ls-remote` 已核验远端 ref 与本地 HEAD 一致。当前工作树未触碰其他用户文件。
- 下一步：回到产品代码会话，优先完成 SoCal 独立验证基线；产品代码测试仍留待代码变更会话执行。
- Git 状态：截至状态提交 `430aa3f`，分支 `codex/rangitoto-review` 已与 `origin/codex/rangitoto-review` 的远端 ref、跟踪状态和工作树核验一致；本次收尾记录随后的修订继续按同一流程同步。

### 2026-12-03：双分支合入 main 与静态检查修复

- 当前进度：在隔离工作树中将远端两个领先分支 `codex/rangitoto-active-learning-round-01`（`de35434`）和 `codex/rangitoto-review`（`af5f25e`）合并回 `main`（合并提交 `de9abb7`）；按已确认协作规则解决 3 处冲突（保留删除 `.agent-lanes/player-identity/worklog.md`，合并 `README.md`，保留已实现口径的 `docs/superpowers/plans/2026-09-01-socal-cup-independent-validation.md`）。另在 `a055545` 修复 `src/spiketrace/identity/__init__.py`、`src/spiketrace/identity/models.py` 和 `tests/identity/test_identity.py` 既有的 6 处 Ruff 静态检查警告。
- 范围边界：按用户要求，本次仅合并两个远端分支至 `main`，主工作区（`E:\Spike-Trace`，当前停留在 `codex/rangitoto-review`）内未提交的本地 SoCal 36 项金标准、两页 Excel 工具与状态日志增量原样保留，未触碰。
- 实际验证：`python -m unittest discover -s tests -v`（隔离工作树 `src`）运行 425 项，424 通过、1 项跳过（Windows symlink 权限，环境 `cv2=5.0.0`，超出项目声明的 `<5` 约束，后续应在符合约束环境复跑）；`ruff check src tests` 全部通过（0 错误）；`python -m compileall -q src tests` 通过；`git diff --check` 通过。Node/Excel 工具测试因当前主机 PATH 未检测到 `node` 且本地缺少 `node_modules/` 而跳过（本次合并未修改任何 `tools/*.mjs` 文件）。
- 阻塞项：SoCal 独立验证人工真值锁定与首个独立 `val` 基线仍未完成；主工作区既有本地 SoCal/Excel 增量尚待后续会话整理合入 `main`。
- 下一步：推送 `main` 至 `origin/main` 并核验远端 ref，清理已合并的副工作树与本地 `codex/rangitoto-active-learning-round-01` 分支；后续再决定何时将主工作区本地 SoCal/Excel 增量整合到 `main`。
- Git 状态：当前分支 `main`，待提交本状态日志并推送到 `origin/main` 完成远端核验。
