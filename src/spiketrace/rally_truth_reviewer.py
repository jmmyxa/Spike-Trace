from __future__ import annotations

import json
import math
import mimetypes
import threading
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .clip_reviewer import parse_byte_range
from .constants import ACTION_LABELS
from .domain import VideoMetadata
from .errors import SpikeTraceError, ValidationError
from .validation_contract import ValidationVideoBinding
from .validation_truth import init_truth_draft, validate_truth_draft

TRUTH_KEY_ACTIONS: tuple[tuple[str, str, str], ...] = (
    ("1", "serve", "发球"),
    ("2", "receive", "一传"),
    ("3", "set", "二传"),
    ("4", "attack", "扣球"),
    ("5", "block", "拦网"),
    ("6", "dig", "防守"),
    ("7", "free_ball", "无攻过网"),
)

VALID_TRUTH_LABELS = frozenset(ACTION_LABELS) | {"free_ball"}
VALID_VISIBILITY_KINDS = frozenset({"fully_occluded", "off_camera", "unresolved"})


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _binding_from_draft(payload: dict[str, Any], video_path: Path) -> ValidationVideoBinding:
    video_info = payload["video"]
    meta_info = video_info["metadata"]
    metadata = VideoMetadata(
        path=video_path,
        fps=float(meta_info["fps"]),
        frame_count=int(meta_info["frame_count"]),
        width=int(meta_info["width"]),
        height=int(meta_info["height"]),
        duration_seconds=float(meta_info["duration_seconds"]),
    )
    return ValidationVideoBinding(
        match_id=str(video_info["match_id"]),
        video_path=video_path,
        video_root=video_path.parent,
        repo_video_path=str(video_info["video_path"]),
        sha256=str(video_info["sha256"]),
        metadata=metadata,
    )


@dataclass
class RallyTruthStore:
    draft_path: Path
    video_path: Path
    payload: dict[str, Any]
    team_hint: str = "C2：黑/深灰迷彩队服 · 自由人橙白 99 号"

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        draft_json_path: str | Path,
        *,
        queue_json_path: str | Path | None = None,
        video_path: str | Path | None = None,
        team_hint: str = "C2：黑/深灰迷彩队服 · 自由人橙白 99 号",
    ) -> RallyTruthStore:
        draft_path = Path(draft_json_path).expanduser().resolve()
        if not draft_path.is_file():
            if queue_json_path is None:
                raise FileNotFoundError(
                    f"Truth draft JSON not found: {draft_path}. Pass --queue to initialize it."
                )
            init_truth_draft(queue_json_path, draft_path, code_sha="web-truth-reviewer")

        payload = json.loads(draft_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("state") != "draft":
            raise SpikeTraceError("Truth file must be an unlocked draft JSON (state='draft').")
        if not isinstance(payload.get("coverage"), list):
            raise SpikeTraceError("Truth draft JSON is missing a valid 'coverage' list.")

        resolved_video: Path | None = None
        if video_path is not None:
            resolved_video = Path(video_path).expanduser().resolve()
        else:
            video_info = payload.get("video", {})
            meta_info = video_info.get("metadata", {}) if isinstance(video_info, dict) else {}
            candidate_path = meta_info.get("path") or (
                video_info.get("video_path") if isinstance(video_info, dict) else None
            )
            if isinstance(candidate_path, str) and candidate_path:
                candidate = Path(candidate_path).expanduser()
                resolved_video = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (draft_path.parent / candidate).resolve()
                )
        if resolved_video is None or not resolved_video.is_file():
            raise FileNotFoundError(
                f"Source video not found: {resolved_video or '(unspecified)'}. "
                "Pass --video to specify the source video path."
            )

        return cls(
            draft_path=draft_path,
            video_path=resolved_video,
            payload=payload,
            team_hint=team_hint,
        )

    def _find_segment(self, rally_id: str) -> dict[str, Any]:
        for seg in self.payload["coverage"]:
            if seg.get("rally_id") == rally_id:
                return seg
        raise KeyError(f"Unknown rally_id: {rally_id}")

    def _rally_actions(self, rally_id: str) -> list[dict[str, Any]]:
        actions = [
            action
            for action in self.payload["actions"]
            if action.get("rally_id") == rally_id
        ]
        actions.sort(key=lambda item: (float(item["start_seconds"]), float(item["end_seconds"]), str(item["action_ref"])))
        return actions

    def _rally_visibility(self, rally_id: str) -> list[dict[str, Any]]:
        events = [
            item
            for item in self.payload["visibility_events"]
            if item.get("rally_id") == rally_id
        ]
        events.sort(key=lambda item: (float(item["start_seconds"]), float(item["end_seconds"]), str(item["event_ref"])))
        return events

    def _persist_locked(self) -> None:
        self.payload["actions"].sort(
            key=lambda item: (
                float(item["start_seconds"]),
                float(item["end_seconds"]),
                str(item["action_ref"]),
            )
        )
        self.payload["visibility_events"].sort(
            key=lambda item: (
                float(item["start_seconds"]),
                float(item["end_seconds"]),
                str(item["event_ref"]),
            )
        )
        _atomic_write_json(self.draft_path, self.payload)

    def _rally_conclusion(self, seg: dict[str, Any], action_count: int) -> str:
        if not seg.get("coverage_confirmed"):
            return "pending"
        status = seg.get("status")
        if status == "non_rally":
            return "non_rally"
        if status == "unusable":
            return "unusable"
        if seg.get("no_c2_action") is True:
            return "zero_touch"
        if action_count > 0:
            return "normal_rally"
        return "pending"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            rallies = []
            confirmed_count = 0
            for idx, seg in enumerate(self.payload["coverage"], start=1):
                rally_id = str(seg["rally_id"])
                actions = self._rally_actions(rally_id)
                vis_events = self._rally_visibility(rally_id)
                conclusion = self._rally_conclusion(seg, len(actions))
                if conclusion != "pending":
                    confirmed_count += 1
                rallies.append(
                    {
                        "index": idx,
                        "rally_id": rally_id,
                        "segment_id": seg["segment_id"],
                        "set_index": seg.get("set_index"),
                        "team_side": seg.get("team_side"),
                        "start_seconds": float(seg["start_seconds"]),
                        "end_seconds": float(seg["end_seconds"]),
                        "status": seg.get("status"),
                        "coverage_confirmed": bool(seg.get("coverage_confirmed")),
                        "all_c2_actions_checked": bool(seg.get("all_c2_actions_checked")),
                        "no_c2_action": seg.get("no_c2_action"),
                        "conclusion": conclusion,
                        "actions": actions,
                        "visibility_events": vis_events,
                    }
                )
            return {
                "match_id": self.payload["video"]["match_id"],
                "video_name": self.video_path.name,
                "draft_path": str(self.draft_path),
                "team_hint": self.team_hint,
                "duration_seconds": float(self.payload["video"]["metadata"]["duration_seconds"]),
                "key_actions": [
                    {"key": key, "label": label, "zh": zh}
                    for key, label, zh in TRUTH_KEY_ACTIONS
                ],
                "summary": {
                    "total_rallies": len(rallies),
                    "confirmed_rallies": confirmed_count,
                    "total_actions": len(self.payload["actions"]),
                    "total_visibility_events": len(self.payload["visibility_events"]),
                },
                "rallies": rallies,
            }

    def add_action(
        self,
        *,
        rally_id: str,
        label: str,
        timestamp_seconds: float,
        duration_seconds: int = 1,
        notes: str = "",
    ) -> dict[str, Any]:
        if label not in VALID_TRUTH_LABELS:
            raise ValueError(f"Invalid label: {label}")
        if isinstance(timestamp_seconds, bool) or not math.isfinite(float(timestamp_seconds)):
            raise ValueError("timestamp_seconds must be finite.")
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be a positive integer.")

        with self._lock:
            seg = self._find_segment(rally_id)
            rally_start = float(seg["start_seconds"])
            rally_end = float(seg["end_seconds"])
            min_sec = math.ceil(rally_start)
            max_end = math.floor(rally_end)
            if max_end - min_sec < duration_seconds:
                raise ValueError(
                    "Rally interval is too short to place a whole-second action; widen rally bounds first."
                )

            existing = self._rally_actions(rally_id)
            desired = max(min_sec, min(math.floor(float(timestamp_seconds)), max_end - duration_seconds))
            chosen: int | None = None
            for candidate in (desired, desired + 1, desired - 1):
                if candidate < min_sec or candidate + duration_seconds > max_end:
                    continue
                overlaps = any(
                    candidate < float(item["end_seconds"]) and candidate + duration_seconds > float(item["start_seconds"])
                    for item in existing
                )
                if not overlaps:
                    chosen = candidate
                    break
            if chosen is None:
                raise ValueError(
                    f"Second {desired}s already has an action in {rally_id}; delete or move it first."
                )

            used_refs = {str(item["action_ref"]) for item in self.payload["actions"]}
            seq = 1
            while f"{rally_id}/action-{seq:03d}" in used_refs:
                seq += 1
            action_ref = f"{rally_id}/action-{seq:03d}"

            record: dict[str, Any] = {
                "action_ref": action_ref,
                "match_id": str(self.payload["video"]["match_id"]),
                "rally_id": rally_id,
                "label": label,
                "projected_label": "background" if label == "free_ball" else label,
                "start_seconds": chosen,
                "end_seconds": chosen + duration_seconds,
                "visibility": "visible",
                "evidence": "direct_video",
                "player_number": None,
                "notes": str(notes).strip(),
            }
            self.payload["actions"].append(record)
            seg["status"] = "rally"
            seg["no_c2_action"] = False
            self._persist_locked()
            return dict(record)

    def update_action(
        self,
        *,
        action_ref: str,
        label: str | None = None,
        start_seconds: int | None = None,
        end_seconds: int | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            target = None
            for item in self.payload["actions"]:
                if item.get("action_ref") == action_ref:
                    target = item
                    break
            if target is None:
                raise KeyError(f"Unknown action_ref: {action_ref}")
            rally_id = str(target["rally_id"])
            seg = self._find_segment(rally_id)
            new_label = target["label"] if label is None else label
            if new_label not in VALID_TRUTH_LABELS:
                raise ValueError(f"Invalid label: {new_label}")
            new_start = int(target["start_seconds"]) if start_seconds is None else int(start_seconds)
            new_end = int(target["end_seconds"]) if end_seconds is None else int(end_seconds)
            if new_end <= new_start or new_start < float(seg["start_seconds"]) or new_end > float(seg["end_seconds"]):
                raise ValueError("Action whole-second bounds must fit within the rally.")
            for other in self._rally_actions(rally_id):
                if other["action_ref"] == action_ref:
                    continue
                if new_start < float(other["end_seconds"]) and new_end > float(other["start_seconds"]):
                    raise ValueError("Updated action overlaps another action in the same rally.")
            target["label"] = new_label
            target["projected_label"] = "background" if new_label == "free_ball" else new_label
            target["start_seconds"] = new_start
            target["end_seconds"] = new_end
            if notes is not None:
                target["notes"] = str(notes).strip()
            self._persist_locked()
            return dict(target)

    def delete_action(self, action_ref: str) -> None:
        with self._lock:
            before = len(self.payload["actions"])
            removed_rally: str | None = None
            kept = []
            for item in self.payload["actions"]:
                if item.get("action_ref") == action_ref:
                    removed_rally = str(item["rally_id"])
                else:
                    kept.append(item)
            if len(kept) == before:
                raise KeyError(f"Unknown action_ref: {action_ref}")
            self.payload["actions"] = kept
            if removed_rally is not None:
                seg = self._find_segment(removed_rally)
                if not self._rally_actions(removed_rally) and seg.get("no_c2_action") is False:
                    seg["coverage_confirmed"] = False
                    seg["all_c2_actions_checked"] = False
                    seg["no_c2_action"] = None
            self._persist_locked()

    def set_rally_bounds(
        self, *, rally_id: str, start_seconds: float, end_seconds: float
    ) -> dict[str, Any]:
        if (
            isinstance(start_seconds, bool)
            or isinstance(end_seconds, bool)
            or not math.isfinite(float(start_seconds))
            or not math.isfinite(float(end_seconds))
        ):
            raise ValueError("Bounds must be finite numbers.")
        start = round(float(start_seconds), 2)
        end = round(float(end_seconds), 2)
        duration = float(self.payload["video"]["metadata"]["duration_seconds"])
        if start < 0 or end <= start or end > duration:
            raise ValueError("Rally bounds are out of video range.")
        with self._lock:
            seg = self._find_segment(rally_id)
            for action in self._rally_actions(rally_id):
                if float(action["start_seconds"]) < start or float(action["end_seconds"]) > end:
                    raise ValueError(
                        f"Cannot shrink rally bounds past existing action {action['action_ref']}."
                    )
            seg["start_seconds"] = start
            seg["end_seconds"] = end
            seg["boundary_source"] = "manual"
            self._persist_locked()
            return dict(seg)

    def set_rally_conclusion(self, *, rally_id: str, conclusion: str) -> dict[str, Any]:
        with self._lock:
            seg = self._find_segment(rally_id)
            actions = self._rally_actions(rally_id)
            if conclusion == "normal_rally":
                if not actions:
                    raise ValueError("正常回合至少需要标注 1 条 C2 动作；若无触球请按 0 标为零触球回合。")
                seg["status"] = "rally"
                seg["coverage_confirmed"] = True
                seg["all_c2_actions_checked"] = True
                seg["no_c2_action"] = False
            elif conclusion == "zero_touch":
                self.payload["actions"] = [
                    item for item in self.payload["actions"] if item.get("rally_id") != rally_id
                ]
                seg["status"] = "rally"
                seg["coverage_confirmed"] = True
                seg["all_c2_actions_checked"] = True
                seg["no_c2_action"] = True
            elif conclusion in {"non_rally", "unusable"}:
                self.payload["actions"] = [
                    item for item in self.payload["actions"] if item.get("rally_id") != rally_id
                ]
                self.payload["visibility_events"] = [
                    item for item in self.payload["visibility_events"] if item.get("rally_id") != rally_id
                ]
                seg["status"] = conclusion
                seg["coverage_confirmed"] = True
                seg["all_c2_actions_checked"] = True
                seg["no_c2_action"] = None
            elif conclusion == "pending":
                seg["status"] = "rally"
                seg["coverage_confirmed"] = False
                seg["all_c2_actions_checked"] = False
                seg["no_c2_action"] = None
            else:
                raise ValueError(f"Unknown conclusion: {conclusion}")
            self._persist_locked()
            return dict(seg)

    def add_visibility_event(
        self,
        *,
        rally_id: str,
        kind: str,
        start_seconds: float,
        end_seconds: float,
        notes: str = "",
    ) -> dict[str, Any]:
        if kind not in VALID_VISIBILITY_KINDS:
            raise ValueError(f"Invalid visibility kind: {kind}")
        start = round(float(start_seconds), 2)
        end = round(float(end_seconds), 2)
        duration = float(self.payload["video"]["metadata"]["duration_seconds"])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start or end > duration:
            raise ValueError("Visibility bounds are invalid.")
        with self._lock:
            self._find_segment(rally_id)
            used_refs = {str(item["event_ref"]) for item in self.payload["visibility_events"]}
            seq = 1
            while f"{rally_id}/vis-{seq:03d}" in used_refs:
                seq += 1
            record = {
                "event_ref": f"{rally_id}/vis-{seq:03d}",
                "rally_id": rally_id,
                "kind": kind,
                "start_seconds": start,
                "end_seconds": end,
                "notes": str(notes).strip(),
            }
            self.payload["visibility_events"].append(record)
            self._persist_locked()
            return dict(record)

    def delete_visibility_event(self, event_ref: str) -> None:
        with self._lock:
            before = len(self.payload["visibility_events"])
            self.payload["visibility_events"] = [
                item for item in self.payload["visibility_events"] if item.get("event_ref") != event_ref
            ]
            if len(self.payload["visibility_events"]) == before:
                raise KeyError(f"Unknown event_ref: {event_ref}")
            self._persist_locked()

    def validate_draft(self) -> dict[str, Any]:
        with self._lock:
            self._persist_locked()
            binding = _binding_from_draft(self.payload, self.video_path)
            try:
                truth = validate_truth_draft(self.draft_path, binding=binding)
            except ValidationError as exc:
                return {"ok": False, "error": str(exc)}
            return {
                "ok": True,
                "coverage_segments": len(truth.coverage),
                "visible_actions": sum(1 for a in truth.actions if a.visibility == "visible"),
                "visibility_events": len(truth.visibility_events),
            }


_HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spike-Trace 36 回合真值标注（Prediction-Blind）</title>
<style>
  :root { color-scheme: dark; --bg: #0f1117; --card: #171a23; --border: #2a3040; --text: #e6ebf5; --muted: #96a0b5; --accent: #4f8cff; --ok: #2ecc71; --warn: #f5a623; --danger: #ff5c5c; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; padding: 10px 16px; border-bottom: 1px solid var(--border); background: var(--card); }
  .title { font-weight: 700; font-size: 15px; }
  .team-banner { padding: 8px 14px; background: #1d263b; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; font-size: 13px; }
  .side-pill { padding: 3px 10px; border-radius: 999px; font-weight: 700; background: #264d8c; color: #fff; }
  .side-pill.far { background: #6b3d8f; }
  .layout { display: grid; grid-template-columns: minmax(440px, 1.55fr) minmax(340px, 1fr); gap: 14px; padding: 14px; max-width: 1500px; margin: 0 auto; }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 13px; }
  video { width: 100%; border-radius: 8px; background: #000; max-height: 60vh; }
  .controls { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin-top: 9px; }
  button, select, input { background: #222736; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1f4b8f; border-color: var(--accent); font-weight: 600; }
  button.ok { background: #164028; border-color: var(--ok); font-weight: 600; }
  button.warn { background: #3b2c12; border-color: var(--warn); }
  button.danger { background: #3c1818; border-color: var(--danger); }
  .key-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 7px; margin: 10px 0; }
  .key-btn { display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; font-weight: 600; }
  .kbd { padding: 1px 6px; border-radius: 4px; background: #0f1117; border: 1px solid var(--border); font-size: 12px; color: var(--accent); }
  .list { display: flex; flex-direction: column; gap: 6px; max-height: 220px; overflow-y: auto; margin: 8px 0; }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 6px 8px; background: #12151e; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; }
  .badge { padding: 2px 7px; border-radius: 999px; font-size: 12px; background: #23293a; }
  .badge.ok { background: #143324; color: var(--ok); }
  .badge.warn { background: #3b2a12; color: var(--warn); }
  .bounds { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .help { font-size: 12px; color: var(--muted); line-height: 1.55; margin-top: 8px; }
  .toast { font-size: 13px; min-height: 20px; margin-top: 6px; color: var(--ok); }
  .toast.err { color: var(--danger); }
  .time-readout { font-family: ui-monospace, Consolas, monospace; font-size: 14px; color: #8ab4ff; font-weight: 600; }
</style>
</head>
<body>
<header>
  <div class="title">Spike-Trace 36 回合真值标注 <span style="font-weight:400;color:var(--muted);font-size:12px;">(Prediction-Blind · 无模型预测)</span></div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
    <span id="progressText" style="font-size:13px;color:var(--muted);">加载中...</span>
    <select id="rallySelect"></select>
    <button id="validateBtn" class="primary">校验真值草稿</button>
  </div>
</header>
<div class="team-banner">
  <div>
    <span id="setSideBadge" class="side-pill">-</span>
    <span id="teamHint" style="margin-left:10px;">-</span>
  </div>
  <div class="time-readout" id="timeReadout">当前播放：00:00.0 (0s)</div>
</div>
<main class="layout">
  <section class="panel">
    <video id="player" controls preload="auto" src="/video"></video>
    <div class="controls">
      <button id="prevBtn">← 上一回合 (A)</button>
      <button id="replayBtn">重播本回合 (R)</button>
      <button id="nextBtn">下一回合 (D) →</button>
      <button id="back5Btn">-5s</button>
      <button id="back1Btn">-1s (J)</button>
      <button id="fwd1Btn">+1s (L)</button>
      <button id="fwd5Btn">+5s</button>
      <label style="font-size:12px;color:var(--muted);">倍速
        <select id="rateSelect"><option value="0.5">0.5x</option><option value="0.75" selected>0.75x</option><option value="1">1.0x</option></select>
      </label>
      <label style="font-size:12px;color:var(--muted);cursor:pointer;"><input type="checkbox" id="loopToggle" checked> 循环本回合</label>
    </div>
    <div class="bounds">
      <span>回合边界：</span>
      <input id="rallyStartInput" type="number" step="0.5" style="width:82px;">
      <span>至</span>
      <input id="rallyEndInput" type="number" step="0.5" style="width:82px;">
      <button id="setStartNowBtn">设为当前起点</button>
      <button id="setEndNowBtn">设为当前终点</button>
      <button id="saveBoundsBtn">保存边界</button>
    </div>
    <div class="help">
      <b>看视频实时打点</b>：C2 触球瞬间直接按 <b>1–7</b> 自动记下当前整秒（可连按打多条动作）· <b>Enter</b> 确认本回合跳下一条 ·
      <b>0</b> 零触球回合 · <b>N</b> 非回合（误候选） · <b>U</b> 不可用 · <b>O</b> 标记遮挡2秒 · <b>Z/Backspace</b> 撤销末条动作 · <b>Space</b> 暂停/播放
    </div>
  </section>
  <section class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong id="rallyHeader">-</strong>
      <span id="statusBadge" class="badge warn">待确认</span>
    </div>
    <div id="keyGrid" class="key-grid"></div>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;">
      <span style="font-size:12px;color:var(--muted);">本回合已标 C2 动作（整秒窗口，空白秒自动算 background）</span>
      <button id="undoActionBtn" style="padding:3px 8px;font-size:12px;">撤销末条 (Z)</button>
    </div>
    <div id="actionList" class="list"></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:8px;">
      <button id="confirmNormalBtn" class="ok">Enter：确认本回合 → 下一条</button>
      <button id="zeroTouchBtn" class="warn">0：零触球回合（对手失误）</button>
      <button id="nonRallyBtn">N：非回合（误候选）</button>
      <button id="unusableBtn" class="danger">U：不可用</button>
    </div>
    <div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:12px;color:var(--muted);">遮挡 / 镜头外排除区间（可选）</span>
        <div style="display:flex;gap:5px;">
          <select id="visKindSelect" style="font-size:12px;padding:3px 6px;">
            <option value="fully_occluded">完全遮挡</option>
            <option value="off_camera">镜头外</option>
            <option value="unresolved">无法判断</option>
          </select>
          <button id="addVisBtn" style="padding:3px 8px;font-size:12px;">O：当前秒+2s</button>
        </div>
      </div>
      <div id="visList" class="list" style="max-height:100px;"></div>
    </div>
    <div id="toast" class="toast"></div>
  </section>
</main>
<script>
let state = null;
let idx = 0;

const player = document.getElementById("player");
const rallySelect = document.getElementById("rallySelect");
const rateSelect = document.getElementById("rateSelect");
const loopToggle = document.getElementById("loopToggle");
const rallyStartInput = document.getElementById("rallyStartInput");
const rallyEndInput = document.getElementById("rallyEndInput");
const toast = document.getElementById("toast");

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = (sec - m * 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}
function showToast(msg, isErr = false) {
  toast.textContent = msg;
  toast.className = "toast" + (isErr ? " err" : "");
}
function currentRally() { return state?.rallies[idx] || null; }

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || ("请求失败 " + res.status), true);
    return null;
  }
  if (data.state) state = data.state;
  return data;
}

function seekToRally(startOverride) {
  const r = currentRally();
  if (!r) return;
  player.currentTime = startOverride !== undefined ? startOverride : r.start_seconds;
  player.playbackRate = parseFloat(rateSelect.value) || 0.75;
  player.play().catch(() => {});
}

player.addEventListener("timeupdate", () => {
  const t = player.currentTime || 0;
  document.getElementById("timeReadout").textContent = `当前播放：${fmtTime(t)} (${Math.floor(t)}s)`;
  const r = currentRally();
  if (r && loopToggle.checked && t >= r.end_seconds) {
    player.currentTime = r.start_seconds;
  }
});

function jumpNextUnconfirmed() {
  for (let i = idx + 1; i < state.rallies.length; i++) {
    if (state.rallies[i].conclusion === "pending") { idx = i; render(true); return; }
  }
  for (let i = 0; i < idx; i++) {
    if (state.rallies[i].conclusion === "pending") { idx = i; render(true); return; }
  }
  if (idx < state.rallies.length - 1) idx++;
  render(true);
}

function render(autoSeek) {
  const s = state.summary;
  document.getElementById("progressText").textContent =
    `已确认 ${s.confirmed_rallies}/${s.total_rallies} 回合 · 已标动作 ${s.total_actions} 条`;
  document.getElementById("teamHint").textContent = state.team_hint;

  rallySelect.innerHTML = "";
  const labelsMap = { pending: "○ 待标", normal_rally: "✓ 正常", zero_touch: "✓ 零触球", non_rally: "× 非回合", unusable: "! 不可用" };
  state.rallies.forEach((r, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `#${r.index} 第${r.set_index}局 ${fmtTime(r.start_seconds)} (${labelsMap[r.conclusion] || r.conclusion}, ${r.actions.length}动作)`;
    if (i === idx) opt.selected = true;
    rallySelect.appendChild(opt);
  });

  const r = currentRally();
  if (!r) return;
  const sideZh = r.team_side === "near" ? "近端 (near)" : "远端 (far)";
  const badge = document.getElementById("setSideBadge");
  badge.textContent = `第 ${r.set_index} 局 · C2 在${sideZh}`;
  badge.className = "side-pill" + (r.team_side === "far" ? " far" : "");

  document.getElementById("rallyHeader").textContent =
    `#${r.index}/${state.rallies.length} · ${r.rally_id} (${fmtTime(r.start_seconds)} - ${fmtTime(r.end_seconds)})`;
  const sb = document.getElementById("statusBadge");
  sb.textContent = labelsMap[r.conclusion] || r.conclusion;
  sb.className = "badge " + (r.conclusion === "pending" ? "warn" : "ok");

  rallyStartInput.value = r.start_seconds.toFixed(2);
  rallyEndInput.value = r.end_seconds.toFixed(2);

  const grid = document.getElementById("keyGrid");
  grid.innerHTML = "";
  for (const ka of state.key_actions) {
    const btn = document.createElement("button");
    btn.className = "key-btn";
    btn.innerHTML = `<span>${ka.label} <span style="color:var(--muted);font-weight:400;">${ka.zh}</span></span><span class="kbd">${ka.key}</span>`;
    btn.onclick = () => stampAction(ka.label);
    grid.appendChild(btn);
  }

  const list = document.getElementById("actionList");
  list.innerHTML = "";
  if (!r.actions.length) {
    list.innerHTML = `<div style="font-size:12px;color:var(--muted);padding:6px;">暂无动作 —— 播放到 C2 触球时直接按数字键 1–7</div>`;
  } else {
    for (const a of r.actions) {
      const row = document.createElement("div");
      row.className = "row";
      row.innerHTML = `<span><b>${a.label}</b> · ${fmtTime(a.start_seconds)}–${fmtTime(a.end_seconds)} (${a.start_seconds}s)</span>`;
      const btns = document.createElement("span");
      btns.style.display = "flex";
      btns.style.gap = "4px";
      const playB = document.createElement("button"); playB.textContent = "▶"; playB.style.padding = "2px 6px";
      playB.onclick = () => seekToRally(Math.max(r.start_seconds, a.start_seconds - 0.5));
      const mB = document.createElement("button"); mB.textContent = "-1s"; mB.style.padding = "2px 6px";
      mB.onclick = () => shiftAction(a, -1);
      const pB = document.createElement("button"); pB.textContent = "+1s"; pB.style.padding = "2px 6px";
      pB.onclick = () => shiftAction(a, 1);
      const dB = document.createElement("button"); dB.textContent = "删"; dB.className = "danger"; dB.style.padding = "2px 6px";
      dB.onclick = () => deleteAction(a.action_ref);
      btns.append(playB, mB, pB, dB);
      row.appendChild(btns);
      list.appendChild(row);
    }
  }

  const visList = document.getElementById("visList");
  visList.innerHTML = "";
  for (const v of r.visibility_events) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<span>${v.kind} · ${fmtTime(v.start_seconds)}–${fmtTime(v.end_seconds)}</span>`;
    const dB = document.createElement("button"); dB.textContent = "删"; dB.className = "danger"; dB.style.padding = "2px 6px";
    dB.onclick = async () => {
      const d = await apiPost("/api/visibility/delete", { event_ref: v.event_ref });
      if (d) { showToast("已删除可见性区间"); render(false); }
    };
    row.appendChild(dB);
    visList.appendChild(row);
  }
  if (autoSeek) seekToRally();
}

async function stampAction(label) {
  const r = currentRally();
  if (!r) return;
  const t = player.currentTime || r.start_seconds;
  const d = await apiPost("/api/action/add", { rally_id: r.rally_id, label, timestamp_seconds: t });
  if (d) {
    showToast(`已记录 ${label} @ ${d.action.start_seconds}s–${d.action.end_seconds}s`);
    render(false);
  }
}

async function shiftAction(action, delta) {
  const d = await apiPost("/api/action/update", {
    action_ref: action.action_ref,
    start_seconds: action.start_seconds + delta,
    end_seconds: action.end_seconds + delta,
  });
  if (d) { showToast(`已调整至 ${d.action.start_seconds}s`); render(false); }
}

async function deleteAction(ref) {
  const d = await apiPost("/api/action/delete", { action_ref: ref });
  if (d) { showToast("已删除动作"); render(false); }
}

async function setConclusion(conclusion, advance) {
  const r = currentRally();
  if (!r) return;
  const d = await apiPost("/api/rally/conclusion", { rally_id: r.rally_id, conclusion });
  if (d) {
    showToast(`#${r.index} 已标记：${conclusion}`);
    if (advance) jumpNextUnconfirmed(); else render(false);
  }
}

document.getElementById("prevBtn").onclick = () => { if (idx > 0) { idx--; render(true); } };
document.getElementById("nextBtn").onclick = () => { if (idx < state.rallies.length - 1) { idx++; render(true); } };
document.getElementById("replayBtn").onclick = () => seekToRally();
document.getElementById("back5Btn").onclick = () => { player.currentTime = Math.max(0, player.currentTime - 5); };
document.getElementById("back1Btn").onclick = () => { player.currentTime = Math.max(0, player.currentTime - 1); };
document.getElementById("fwd1Btn").onclick = () => { player.currentTime = player.currentTime + 1; };
document.getElementById("fwd5Btn").onclick = () => { player.currentTime = player.currentTime + 5; };
rateSelect.onchange = () => { player.playbackRate = parseFloat(rateSelect.value) || 0.75; };
rallySelect.onchange = () => { idx = parseInt(rallySelect.value, 10) || 0; render(true); };
document.getElementById("setStartNowBtn").onclick = () => { rallyStartInput.value = (player.currentTime || 0).toFixed(2); };
document.getElementById("setEndNowBtn").onclick = () => { rallyEndInput.value = (player.currentTime || 0).toFixed(2); };
document.getElementById("saveBoundsBtn").onclick = async () => {
  const r = currentRally();
  if (!r) return;
  const d = await apiPost("/api/rally/bounds", {
    rally_id: r.rally_id,
    start_seconds: parseFloat(rallyStartInput.value),
    end_seconds: parseFloat(rallyEndInput.value),
  });
  if (d) { showToast("已保存回合边界"); render(false); }
};
document.getElementById("confirmNormalBtn").onclick = () => setConclusion("normal_rally", true);
document.getElementById("zeroTouchBtn").onclick = () => setConclusion("zero_touch", true);
document.getElementById("nonRallyBtn").onclick = () => setConclusion("non_rally", true);
document.getElementById("unusableBtn").onclick = () => setConclusion("unusable", true);
document.getElementById("undoActionBtn").onclick = () => {
  const r = currentRally();
  if (r && r.actions.length) deleteAction(r.actions[r.actions.length - 1].action_ref);
};
document.getElementById("addVisBtn").onclick = async () => {
  const r = currentRally();
  if (!r) return;
  const s = Math.floor(player.currentTime || r.start_seconds);
  const kind = document.getElementById("visKindSelect").value;
  const d = await apiPost("/api/visibility/add", {
    rally_id: r.rally_id, kind, start_seconds: s, end_seconds: Math.min(r.end_seconds, s + 2),
  });
  if (d) { showToast(`已添加 ${kind} 区间`); render(false); }
};
document.getElementById("validateBtn").onclick = async () => {
  const d = await apiPost("/api/validate", {});
  if (!d) return;
  if (d.ok) {
    showToast(`校验通过！共 ${d.coverage_segments} 个回合，${d.visible_actions} 条可见动作，可以锁定金标准了！`);
  } else {
    showToast(`尚未通过校验：${d.error}`, true);
  }
};

window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  const keyMap = Object.fromEntries((state?.key_actions || []).map(k => [k.key, k.label]));
  if (keyMap[e.key]) { e.preventDefault(); stampAction(keyMap[e.key]); return; }
  if (e.key === "Enter") { e.preventDefault(); setConclusion("normal_rally", true); }
  else if (e.key === "0") { e.preventDefault(); setConclusion("zero_touch", true); }
  else if (e.key === "n" || e.key === "N") { e.preventDefault(); setConclusion("non_rally", true); }
  else if (e.key === "u" || e.key === "U") { e.preventDefault(); setConclusion("unusable", true); }
  else if (e.key === "o" || e.key === "O") { e.preventDefault(); document.getElementById("addVisBtn").click(); }
  else if (e.key === "z" || e.key === "Z" || e.key === "Backspace") { e.preventDefault(); document.getElementById("undoActionBtn").click(); }
  else if (e.key === " ") { e.preventDefault(); player.paused ? player.play() : player.pause(); }
  else if (e.key === "r" || e.key === "R") { e.preventDefault(); seekToRally(); }
  else if (e.key === "j" || e.key === "J") { e.preventDefault(); player.currentTime = Math.max(0, player.currentTime - 1); }
  else if (e.key === "l" || e.key === "L") { e.preventDefault(); player.currentTime = player.currentTime + 1; }
  else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") { if (idx > 0) { idx--; render(true); } }
  else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") { if (idx < state.rallies.length - 1) { idx++; render(true); } }
});

fetch("/api/state").then(r => r.json()).then(data => {
  state = data;
  const firstPending = state.rallies.findIndex(r => r.conclusion === "pending");
  idx = firstPending >= 0 ? firstPending : 0;
  render(true);
});
</script>
</body>
</html>
"""


def dispatch_truth_request(
    store: RallyTruthStore,
    method: str,
    raw_path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    req_headers = {k.lower(): v for k, v in (headers or {}).items()}
    path = urlparse(raw_path).path

    def json_response(status: int, payload: dict[str, object]) -> tuple[int, dict[str, str], bytes]:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return (
            status,
            {
                "Content-Type": "application/json; charset=utf-8",
                "Content-Length": str(len(encoded)),
            },
            encoded,
        )

    if method == "GET":
        if path == "/":
            encoded = _HTML_PAGE.encode("utf-8")
            return (
                int(HTTPStatus.OK),
                {
                    "Content-Type": "text/html; charset=utf-8",
                    "Content-Length": str(len(encoded)),
                },
                encoded,
            )
        if path == "/api/state":
            return json_response(int(HTTPStatus.OK), store.snapshot())
        if path == "/video":
            video = store.video_path
            size = video.stat().st_size
            content_type = mimetypes.guess_type(video.name)[0] or "video/mp4"
            range_header = req_headers.get("range")
            byte_range = parse_byte_range(range_header, size)
            if range_header and byte_range is None:
                return (
                    int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE),
                    {"Content-Range": f"bytes */{size}"},
                    b"",
                )
            if byte_range is not None:
                start, end = byte_range
                length = end - start + 1
                status = int(HTTPStatus.PARTIAL_CONTENT)
                resp_headers = {
                    "Content-Type": content_type,
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{size}",
                    "Content-Length": str(length),
                }
            else:
                start, length = 0, size
                status = int(HTTPStatus.OK)
                resp_headers = {
                    "Content-Type": content_type,
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                }
            with video.open("rb") as handle:
                handle.seek(start)
                data = handle.read(length)
            return status, resp_headers, data
        return json_response(int(HTTPStatus.NOT_FOUND), {"error": "not found"})

    if method == "POST":
        try:
            parsed = json.loads(body.decode("utf-8")) if body else {}
            if path == "/api/action/add":
                action = store.add_action(
                    rally_id=str(parsed["rally_id"]),
                    label=str(parsed["label"]),
                    timestamp_seconds=float(parsed["timestamp_seconds"]),
                    duration_seconds=int(parsed.get("duration_seconds", 1)),
                    notes=str(parsed.get("notes", "")),
                )
                return json_response(
                    int(HTTPStatus.OK), {"action": action, "state": store.snapshot()}
                )
            if path == "/api/action/update":
                action = store.update_action(
                    action_ref=str(parsed["action_ref"]),
                    label=parsed.get("label"),
                    start_seconds=parsed.get("start_seconds"),
                    end_seconds=parsed.get("end_seconds"),
                    notes=parsed.get("notes"),
                )
                return json_response(
                    int(HTTPStatus.OK), {"action": action, "state": store.snapshot()}
                )
            if path == "/api/action/delete":
                store.delete_action(str(parsed["action_ref"]))
                return json_response(int(HTTPStatus.OK), {"state": store.snapshot()})
            if path == "/api/rally/bounds":
                seg = store.set_rally_bounds(
                    rally_id=str(parsed["rally_id"]),
                    start_seconds=float(parsed["start_seconds"]),
                    end_seconds=float(parsed["end_seconds"]),
                )
                return json_response(
                    int(HTTPStatus.OK), {"segment": seg, "state": store.snapshot()}
                )
            if path == "/api/rally/conclusion":
                seg = store.set_rally_conclusion(
                    rally_id=str(parsed["rally_id"]),
                    conclusion=str(parsed["conclusion"]),
                )
                return json_response(
                    int(HTTPStatus.OK), {"segment": seg, "state": store.snapshot()}
                )
            if path == "/api/visibility/add":
                vis = store.add_visibility_event(
                    rally_id=str(parsed["rally_id"]),
                    kind=str(parsed["kind"]),
                    start_seconds=float(parsed["start_seconds"]),
                    end_seconds=float(parsed["end_seconds"]),
                    notes=str(parsed.get("notes", "")),
                )
                return json_response(
                    int(HTTPStatus.OK), {"visibility": vis, "state": store.snapshot()}
                )
            if path == "/api/visibility/delete":
                store.delete_visibility_event(str(parsed["event_ref"]))
                return json_response(int(HTTPStatus.OK), {"state": store.snapshot()})
            if path == "/api/validate":
                return json_response(int(HTTPStatus.OK), store.validate_draft())
            return json_response(int(HTTPStatus.NOT_FOUND), {"error": "not found"})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return json_response(int(HTTPStatus.BAD_REQUEST), {"error": str(exc)})

    return json_response(int(HTTPStatus.METHOD_NOT_ALLOWED), {"error": "method not allowed"})


def create_rally_truth_server(
    store: RallyTruthStore, *, host: str = "127.0.0.1", port: int = 8766
) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_dispatched(self, method: str, body: bytes = b"") -> None:
            if method == "GET" and urlparse(self.path).path == "/video":
                self._stream_video()
                return
            status, resp_headers, data = dispatch_truth_request(
                store,
                method,
                self.path,
                headers=dict(self.headers.items()),
                body=body,
            )
            self.send_response(status)
            for key, value in resp_headers.items():
                self.send_header(key, value)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def do_GET(self) -> None:
            self._write_dispatched("GET")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            self._write_dispatched("POST", body)

        def _stream_video(self) -> None:
            video = store.video_path
            size = video.stat().st_size
            content_type = mimetypes.guess_type(video.name)[0] or "video/mp4"
            range_header = self.headers.get("Range")
            byte_range = parse_byte_range(range_header, size)
            if range_header and byte_range is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            if byte_range is not None:
                start, end = byte_range
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                start, length = 0, size
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with video.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return ThreadingHTTPServer((host, port), _Handler)


def run_rally_truth_server(
    draft_json_path: str | Path,
    *,
    queue_json_path: str | Path | None = None,
    video_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8766,
    team_hint: str = "C2：黑/深灰迷彩队服 · 自由人橙白 99 号",
    open_browser: bool = True,
) -> dict[str, object]:
    store = RallyTruthStore.load(
        draft_json_path,
        queue_json_path=queue_json_path,
        video_path=video_path,
        team_hint=team_hint,
    )
    server = create_rally_truth_server(store, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"Spike-Trace rally truth reviewer running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return {
        "url": url,
        "draft_path": str(store.draft_path),
        "summary": store.snapshot()["summary"],
    }
