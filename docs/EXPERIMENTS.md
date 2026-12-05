# Spike-Trace 实验基线与数据审计

> **维护规则**：本文只保留**当前有效的结构化基线对比表与不可变数据资产审计（区间边界 / 锁定 SHA-256）**。后续出现新基线时直接覆写更新对应条目，不追加历史过程流水账（历史轨迹以 Git log 为准）。

## 1. 动作识别独立验证基线（SoCal Cup 6 分钟金标准）

- **独立验证集**：`data/validation/socal_cup_c2_validation.json`/`.csv`（`socal-cup-final-2025`，`C2 Attack 17-1 Elite`，三局均 `near`，6×1 分钟分层连续比赛，含六类全覆盖 27 条 C2 动作 + 333 秒背景；通过 `verify-validation-truth` 与 `verify-validation-isolation`，零训练泄漏）。

| 方案 | 训练正样本 | 端到端 Event Macro F1 | 关键分层指标 |
| --- | --- | ---: | --- |
| 旧单场 R3D-18 bootstrap | 90 窗口（美德） | `0.000` | — |
| 旧全半场 R3D-18（含 Rangitoto 首轮） | 214 行（美德 + Rangitoto） | `0.266` | `tIoU0.5 = 0.094` |
| **新四层主线（球+姿态+10× 紧致裁剪融合+1-2-3 Viterbi）** | **111 条旧正样本（零 SoCal 标注）** | **`0.349`** | 球检出 `81.8%`；Pose `88.2%`；零训练触球召回 `85.2% (23/27)`（Contact F1 `0.657`）；紧致裁剪分类 Acc `66.7%`（Macro F1 `0.545`）；端到端 `TP = 14/27 (51.9%)` |

---

## 2. 球员身份 OCR 审计基线（跨比赛 7 回合）

- **评估范围**：美德 720p + Rangitoto 1080p 共 7 回合、55 条人工复核轨迹（未触碰 SoCal 独立验证集）。
- **核心管线**：`yolo11s-pose.pt` + 固定机位 BoT-SORT（`gmc_method=None, with_reid=True`）+ CIE-LAB `(a*, b*)` 色度纯度切分 + 高置信 OCR 跳变切分 + `RapidDet + PARSeq` 球衣 OCR + 多帧防低置信/非花名册反超门禁 + 同帧同号唯一性降级。

| 指标 | 结果 | 备注 |
| --- | --- | --- |
| AI 自动确认精确率 | **`100.0%`（34 / 34）** | 零误确认 |
| AI 自动覆盖率 | **`79.1%`（34 / 43）** | 美德近端 `15/15`、远端 `3/3`；Rangitoto 1080p 近端 `16/16`（覆盖率 `94.1%`） |
| 动作-身份旁路联调审计（美德 `B02-R01`~`B02-R04`，16 动作） | 近端 `10/10`、远端 `3/6` 有已确认我方轨迹重叠 | 近端 `10/10` 存在多人同时重叠，确认需结合四层主线的触球 `player_bbox_xyxy` 判别主动作人 |

---

## 3. 不可变数据资产与审计基线

### 3.1 美国队 vs 德国队（2024 奥运，720p / 30 FPS，全部属 `train`）

- 权威训练清单：`data/annotations/usa_germany_2024_annotations_expanded_batch_02.csv`（SHA-256 `17fab8ffa9bf6d77c896491aa7da7e15920679ff9bda8cbb207259e89815ef2d`），共 90 条 / 80.9 秒：`attack` 8、`background` 39、`block` 12、`dig` 6、`receive` 6、`serve` 11、`set` 8。
- 已确认主动比赛半场区间（`usa_side_segments`，边界容差 `1.0s`，局间与第 5 局换边空档保留为空白）：

| 局次/阶段 | 视频时间 | 秒数 | 我方位置 | 裁剪 |
| --- | --- | ---: | --- | --- |
| 第 1 局 | `00:01:14-00:25:04` | `74-1504` | 远端 `far` | `0,0,1280,430` |
| 第 2 局 | `00:28:44-00:51:24` | `1724-3084` | 近端 `near` | `0,170,1280,720` |
| 第 3 局 | `00:55:23-01:19:36` | `3323-4776` | 远端 `far` | `0,0,1280,430` |
| 第 4 局 | `01:23:34-01:48:03` | `5014-6483` | 近端 `near` | `0,170,1280,720` |
| 第 5 局换边前 | `01:51:51-01:58:31` | `6711-7111` | 近端 `near` | `0,170,1280,720` |
| 第 5 局换边后 | `01:59:54-02:07:55` | `7194-7675` | 远端 `far` | `0,0,1280,430` |

### 3.2 Rangitoto 首轮主动学习六文件 Bundle（1080p / 30 FPS，全部属 `train`）

- 源视频 SHA-256：`0102bf5de66a86677581155d1d2e723621a2a45d5c74b0757a8a256387204fbf`（far 裁剪 `0,0,1920,645`，near 裁剪 `0,255,1920,1080`）。
- 不可覆盖发布目录：`data/annotations/rangitoto_round_01/`（40 短片、83 条人工记录；86 动作观察、4 结果观察、1 连续遮挡、2 镜头外事件；含 `free_ball` 保留原标签且投影为训练 `background`）：

| 文件 | 数据行 | SHA-256 |
| --- | ---: | --- |
| `round-01-results.json` | — | `d60bb415d64d5f9a466fc0e2a8aeab66bff11decd669fac068acabfe8d35cece` |
| `action_training_round_01.csv` | 214 | `2c0ff1900c74622cf99f07527b66fc48b6e18f0462f393234624cd9719012ac6` |
| `round-01-observations.csv` | 90 | `06b26c03c36af9359ca647c109d637edba95c34656c2ae8b97850c8a7647f206` |
| `round-01-visibility-events.csv` | 3 | `6aed06ddb67f3e35c74ac08cb130b09e393bcae996fd5d927b60bffe4b6f9cbd` |
| `round-01-action-participants.csv` | 0 | `97e1b6dd737e1bcdacf6b985503e7933ff7d389f310d470c1706d463be7086bc` |
| `round-01-exports.manifest.json` | — | `af17ed6f5358d01633d90c003f8127d50a0a60a72fd57d6c6f09e849c2f2a0d4` |

### 3.3 外部预训练 YOLO 零样本兼容性基线（历史参考）

- 上游六类权重（不含 `dig`），SHA-256：`bfd7f2354ff15c91839cbe987a069d5f04b2311d296989487c87fb04bddef109`。
- 在美德第一批 73 条清单（阈值 `0.25`，每窗 6 帧）上：严格七类 Accuracy `0.630`（46/73）、Macro F1 `0.344`；六类兼容 Macro F1 `0.367`（正类漏检率高，仅作兼容基线参考）。
