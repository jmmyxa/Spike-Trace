from __future__ import annotations

import csv
import json
import math
import mimetypes
import re
import threading
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .constants import ACTION_LABELS
from .errors import SpikeTraceError

KEY_ACTION_ORDER: tuple[tuple[str, str, str], ...] = (
    ("1", "serve", "发球"),
    ("2", "receive", "一传"),
    ("3", "set", "二传"),
    ("4", "attack", "扣球"),
    ("5", "block", "拦网"),
    ("6", "dig", "防守"),
    ("7", "background", "背景/误检"),
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_byte_range(range_header: str | None, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP Range header into inclusive (start, end) byte bounds."""
    if not range_header or file_size <= 0:
        return None
    match = _RANGE_RE.match(range_header.strip())
    if not match:
        return None
    start_str, end_str = match.groups()
    if not start_str and not end_str:
        return None
    if not start_str:
        suffix = int(end_str)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    if start >= file_size or end < start:
        return None
    return start, min(end, file_size - 1)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


@dataclass
class ClipReviewStore:
    source_events_path: Path
    video_path: Path
    output_json: Path
    items: list[dict[str, Any]]
    decisions: dict[str, dict[str, Any]]
    pad_seconds: float = 1.5
    only_needs_review: bool = True

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        events_json_path: str | Path,
        *,
        video_path: str | Path | None = None,
        output_json: str | Path | None = None,
        pad_seconds: float = 1.5,
        only_needs_review: bool = True,
    ) -> ClipReviewStore:
        if isinstance(pad_seconds, bool) or not math.isfinite(float(pad_seconds)) or pad_seconds < 0:
            raise ValueError("pad_seconds must be a non-negative finite number.")
        source = Path(events_json_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Events JSON not found: {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise SpikeTraceError(
                "Events JSON must contain an object with an 'events' list."
            )

        resolved_video: Path | None = None
        if video_path is not None:
            resolved_video = Path(video_path).expanduser().resolve()
        else:
            video_info = payload.get("video")
            if isinstance(video_info, dict) and isinstance(video_info.get("path"), str):
                candidate = Path(video_info["path"]).expanduser()
                resolved_video = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (source.parent / candidate).resolve()
                )
        if resolved_video is None or not resolved_video.is_file():
            raise FileNotFoundError(
                f"Video file not found: {resolved_video or '(not specified in JSON)'}. "
                "Pass --video to specify the video path explicitly."
            )

        out_path = (
            Path(output_json).expanduser().resolve()
            if output_json is not None
            else source.with_name("reviewed_events.json")
        )
        if out_path == source:
            raise ValueError("output_json cannot overwrite the source events JSON.")

        items: list[dict[str, Any]] = []
        for idx, raw in enumerate(payload["events"], start=1):
            if not isinstance(raw, dict):
                continue
            event_id = str(raw.get("event_id") or f"evt_{idx:06d}")
            if "start_ms" in raw and "end_ms" in raw:
                start_s = round(float(raw["start_ms"]) / 1000.0, 3)
                end_s = round(float(raw["end_ms"]) / 1000.0, 3)
            elif "start_seconds" in raw and "end_seconds" in raw:
                start_s = round(float(raw["start_seconds"]), 3)
                end_s = round(float(raw["end_seconds"]), 3)
            else:
                continue
            items.append(
                {
                    "event_id": event_id,
                    "start_seconds": start_s,
                    "end_seconds": end_s,
                    "predicted_action": str(raw.get("action", "background")),
                    "raw_action": str(raw.get("raw_action", raw.get("action", "background"))),
                    "confidence": float(raw.get("confidence", 0.0)),
                    "status": str(raw.get("status", "predicted")),
                    "rally_index": raw.get("rally_index"),
                    "review_reasons": list(raw.get("review_reasons", [])),
                    "team_side": raw.get("team_side"),
                    "player_number": raw.get("player_number"),
                }
            )

        decisions: dict[str, dict[str, Any]] = {}
        if out_path.is_file():
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and isinstance(saved.get("decisions"), dict):
                decisions = {
                    str(key): dict(val)
                    for key, val in saved["decisions"].items()
                    if isinstance(val, dict)
                }

        has_needs_review = any(item["status"] == "needs_review" for item in items)
        effective_only_needs_review = only_needs_review and has_needs_review
        return cls(
            source_events_path=source,
            video_path=resolved_video,
            output_json=out_path,
            items=items,
            decisions=decisions,
            pad_seconds=float(pad_seconds),
            only_needs_review=effective_only_needs_review,
        )

    def _item_by_id(self, event_id: str) -> dict[str, Any] | None:
        for item in self.items:
            if item["event_id"] == event_id:
                return item
        return None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            merged_items = []
            for item in self.items:
                entry = dict(item)
                decision = self.decisions.get(item["event_id"])
                entry["decision"] = dict(decision) if decision is not None else None
                merged_items.append(entry)
            needs_review_total = sum(
                1 for item in self.items if item["status"] == "needs_review"
            )
            reviewed_total = sum(
                1 for item in self.items if item["event_id"] in self.decisions
            )
            reviewed_needs_review = sum(
                1
                for item in self.items
                if item["status"] == "needs_review" and item["event_id"] in self.decisions
            )
            return {
                "video_name": self.video_path.name,
                "video_path": str(self.video_path),
                "source_events_json": str(self.source_events_path),
                "output_json": str(self.output_json),
                "pad_seconds": self.pad_seconds,
                "only_needs_review": self.only_needs_review,
                "key_actions": [
                    {"key": key, "action": action, "label": label}
                    for key, action, label in KEY_ACTION_ORDER
                ],
                "summary": {
                    "total_events": len(self.items),
                    "needs_review_total": needs_review_total,
                    "reviewed_total": reviewed_total,
                    "reviewed_needs_review": reviewed_needs_review,
                },
                "items": merged_items,
            }

    def record_decision(
        self,
        *,
        event_id: str,
        action: str,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        if action not in ACTION_LABELS:
            raise ValueError(
                f"Invalid action '{action}'. Must be one of: {', '.join(ACTION_LABELS)}"
            )
        with self._lock:
            item = self._item_by_id(event_id)
            if item is None:
                raise KeyError(f"Unknown event_id: {event_id}")
            start = (
                float(item["start_seconds"])
                if start_seconds is None
                else float(start_seconds)
            )
            end = (
                float(item["end_seconds"]) if end_seconds is None else float(end_seconds)
            )
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
            ):
                raise ValueError("start_seconds and end_seconds must satisfy 0 <= start < end.")

            decision = {
                "event_id": event_id,
                "action": action,
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "notes": str(notes).strip(),
                "predicted_action": item["predicted_action"],
                "confidence": item["confidence"],
                "reviewed_at": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
            }
            self.decisions[event_id] = decision
            self._persist_locked()
            return dict(decision)

    def _persist_locked(self) -> None:
        payload = {
            "format_version": 1,
            "source_events_json": str(self.source_events_path),
            "video_path": str(self.video_path),
            "updated_at": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "reviewed_count": len(self.decisions),
            "decisions": self.decisions,
        }
        _atomic_write_json(self.output_json, payload)

    def export_manifest_csv(
        self,
        destination: str | Path | None = None,
        *,
        split: str = "train",
    ) -> Path:
        csv_path = (
            Path(destination).expanduser().resolve()
            if destination is not None
            else self.output_json.with_suffix(".csv")
        )
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = []
            for item in self.items:
                decision = self.decisions.get(item["event_id"])
                if decision is None:
                    continue
                rows.append(
                    {
                        "video_path": str(self.video_path),
                        "start_seconds": f"{float(decision['start_seconds']):.3f}",
                        "end_seconds": f"{float(decision['end_seconds']):.3f}",
                        "label": decision["action"],
                        "team_side": item.get("team_side") or "",
                        "player_number": item.get("player_number") or "",
                        "crop_x1": "",
                        "crop_y1": "",
                        "crop_x2": "",
                        "crop_y2": "",
                        "split": split,
                        "notes": decision.get("notes", ""),
                    }
                )
        fieldnames = (
            "video_path",
            "start_seconds",
            "end_seconds",
            "label",
            "team_side",
            "player_number",
            "crop_x1",
            "crop_y1",
            "crop_x2",
            "crop_y2",
            "split",
            "notes",
        )
        temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(csv_path)
        return csv_path


_HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spike-Trace 极简切片复核器</title>
<style>
  :root { color-scheme: dark; --bg: #0f1117; --card: #171a23; --border: #2a3040; --text: #e6ebf5; --muted: #96a0b5; --accent: #4f8cff; --ok: #2ecc71; --warn: #f5a623; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--card); }
  .title { font-weight: 700; font-size: 16px; }
  .stats { display: flex; gap: 14px; align-items: center; font-size: 13px; color: var(--muted); }
  .layout { display: grid; grid-template-columns: minmax(420px, 1.6fr) minmax(300px, 1fr); gap: 16px; padding: 16px; max-width: 1440px; margin: 0 auto; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  video { width: 100%; border-radius: 8px; background: #000; max-height: 62vh; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
  button, select, input[type="text"], input[type="number"] { background: #222736; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 11px; font-size: 13px; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  .key-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin: 12px 0; }
  .key-btn { display: flex; justify-content: space-between; align-items: center; padding: 10px 12px; font-weight: 600; text-align: left; }
  .key-btn.active { border-color: var(--ok); background: #173326; }
  .kbd { display: inline-block; min-width: 22px; text-align: center; padding: 2px 6px; border-radius: 4px; background: #0f1117; border: 1px solid var(--border); font-size: 12px; color: var(--accent); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #23293a; margin: 2px 4px 2px 0; }
  .badge.warn { background: #3b2a12; color: var(--warn); }
  .badge.ok { background: #143324; color: var(--ok); }
  .meta-row { display: flex; justify-content: space-between; font-size: 13px; margin: 6px 0; color: var(--muted); }
  .meta-row strong { color: var(--text); }
  .bounds { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0; }
  .bounds label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  .notes { width: 100%; margin-top: 6px; }
  .help { font-size: 12px; color: var(--muted); line-height: 1.6; margin-top: 10px; }
  .toast { font-size: 12px; color: var(--ok); min-height: 18px; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div class="title">Spike-Trace 极简切片复核器 <span id="videoName" style="color:var(--muted);font-weight:400;margin-left:8px;"></span></div>
  <div class="stats">
    <span id="progressText">加载中...</span>
    <label style="cursor:pointer;"><input type="checkbox" id="filterNeedsReview"> 仅看 needs_review</label>
    <button id="exportCsvBtn">导出 CSV</button>
  </div>
</header>
<main class="layout">
  <section class="panel">
    <video id="player" controls preload="auto" src="/video"></video>
    <div class="controls">
      <button id="prevBtn">← 上一条 (A)</button>
      <button id="replayBtn">重播切片 (R)</button>
      <button id="nextBtn">下一条 (D) →</button>
      <label style="font-size:12px;color:var(--muted);">倍速
        <select id="rateSelect"><option value="0.5">0.5x</option><option value="0.75">0.75x</option><option value="1" selected>1.0x</option></select>
      </label>
      <label style="font-size:12px;color:var(--muted);">前后缓冲(s)
        <input id="padInput" type="number" step="0.5" min="0" max="10" value="1.5" style="width:68px;">
      </label>
    </div>
    <div class="help">快捷键：<b>1–7</b> 一键确认并跳下一条 · <b>Enter</b> 保留预测 · <b>Space</b> 播放/暂停 · <b>R</b> 重播 · <b>A/D 或 ←/→</b> 切换 · <b>[ / ]</b> 微调起点 ±0.2s</div>
  </section>
  <section class="panel">
    <div class="meta-row"><span>事件编号</span><strong id="eventId">-</strong></div>
    <div class="meta-row"><span>模型预测 / 原始视觉</span><strong id="predAction">-</strong></div>
    <div class="meta-row"><span>置信度 / 回合</span><strong id="confRally">-</strong></div>
    <div id="reasonsBox" style="margin:8px 0;"></div>
    <div class="bounds">
      <label>开始秒数<input id="startInput" type="number" step="0.1" min="0"></label>
      <label>结束秒数<input id="endInput" type="number" step="0.1" min="0"></label>
    </div>
    <input id="notesInput" class="notes" type="text" placeholder="备注（可选，例如遮挡/镜头外/free-ball）">
    <div id="keyGrid" class="key-grid"></div>
    <button id="confirmPredBtn" style="width:100%;padding:9px;font-weight:600;border-color:var(--accent);">Enter：按模型预测确认</button>
    <div id="toast" class="toast"></div>
  </section>
</main>
<script>
let state = null;
let visibleItems = [];
let idx = 0;

const player = document.getElementById("player");
const filterBox = document.getElementById("filterNeedsReview");
const padInput = document.getElementById("padInput");
const rateSelect = document.getElementById("rateSelect");
const startInput = document.getElementById("startInput");
const endInput = document.getElementById("endInput");
const notesInput = document.getElementById("notesInput");
const toast = document.getElementById("toast");

function padSeconds() { return Math.max(0, parseFloat(padInput.value) || 0); }
function currentItem() { return visibleItems[idx] || null; }

function rebuildVisible(keepEventId) {
  const onlyReview = filterBox.checked;
  visibleItems = state.items.filter(it => !onlyReview || it.status === "needs_review");
  if (keepEventId) {
    const found = visibleItems.findIndex(it => it.event_id === keepEventId);
    idx = found >= 0 ? found : Math.min(idx, Math.max(0, visibleItems.length - 1));
  } else {
    const firstUnreviewed = visibleItems.findIndex(it => !it.decision);
    idx = firstUnreviewed >= 0 ? firstUnreviewed : 0;
  }
  renderCurrent(true);
}

function seekToClip() {
  const item = currentItem();
  if (!item) return;
  const s = Math.max(0, (parseFloat(startInput.value) || item.start_seconds) - padSeconds());
  player.currentTime = s;
  player.playbackRate = parseFloat(rateSelect.value) || 1.0;
  player.play().catch(() => {});
}

player.addEventListener("timeupdate", () => {
  const item = currentItem();
  if (!item) return;
  const endBound = (parseFloat(endInput.value) || item.end_seconds) + padSeconds();
  if (player.currentTime >= endBound) {
    const startBound = Math.max(0, (parseFloat(startInput.value) || item.start_seconds) - padSeconds());
    player.currentTime = startBound;
  }
});

function renderCurrent(autoSeek) {
  const s = state.summary;
  document.getElementById("progressText").textContent =
    `已复核 ${s.reviewed_total}/${s.total_events}（待复核 ${s.reviewed_needs_review}/${s.needs_review_total}）· 当前 ${visibleItems.length ? idx + 1 : 0}/${visibleItems.length}`;
  const item = currentItem();
  const grid = document.getElementById("keyGrid");
  grid.innerHTML = "";
  if (!item) {
    document.getElementById("eventId").textContent = "当前筛选下无事件";
    document.getElementById("predAction").textContent = "-";
    document.getElementById("confRally").textContent = "-";
    document.getElementById("reasonsBox").innerHTML = "";
    return;
  }
  const activeAction = item.decision ? item.decision.action : null;
  document.getElementById("eventId").textContent = item.event_id + (item.decision ? " [已复核]" : "");
  document.getElementById("predAction").textContent =
    item.raw_action !== item.predicted_action ? `${item.predicted_action} (原 ${item.raw_action})` : item.predicted_action;
  document.getElementById("confRally").textContent =
    `${(item.confidence * 100).toFixed(1)}% / 回合 ${item.rally_index ?? "-"}`;
  const reasonsBox = document.getElementById("reasonsBox");
  reasonsBox.innerHTML = "";
  const statusBadge = document.createElement("span");
  statusBadge.className = "badge " + (item.status === "auto_accepted" ? "ok" : "warn");
  statusBadge.textContent = item.status;
  reasonsBox.appendChild(statusBadge);
  for (const r of (item.review_reasons || [])) {
    const b = document.createElement("span");
    b.className = "badge warn";
    b.textContent = r;
    reasonsBox.appendChild(b);
  }
  startInput.value = (item.decision ? item.decision.start_seconds : item.start_seconds).toFixed(2);
  endInput.value = (item.decision ? item.decision.end_seconds : item.end_seconds).toFixed(2);
  notesInput.value = item.decision ? (item.decision.notes || "") : "";

  for (const ka of state.key_actions) {
    const btn = document.createElement("button");
    btn.className = "key-btn" + (activeAction === ka.action ? " active" : "");
    btn.innerHTML = `<span>${ka.action} <span style="color:var(--muted);font-weight:400;">${ka.label}</span></span><span class="kbd">${ka.key}</span>`;
    btn.onclick = () => submitDecision(ka.action);
    grid.appendChild(btn);
  }
  if (autoSeek) seekToClip();
}

async function submitDecision(action) {
  const item = currentItem();
  if (!item) return;
  const res = await fetch("/api/decision", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      event_id: item.event_id,
      action,
      start_seconds: parseFloat(startInput.value),
      end_seconds: parseFloat(endInput.value),
      notes: notesInput.value,
    }),
  });
  const data = await res.json();
  if (!res.ok) { toast.textContent = "保存失败: " + (data.error || res.status); return; }
  state = data.state;
  toast.textContent = `已保存 ${item.event_id} → ${action}`;
  const nextIndex = Math.min(idx + 1, Math.max(0, visibleItems.length - 1));
  const nextId = visibleItems[nextIndex] ? visibleItems[nextIndex].event_id : null;
  rebuildVisible(nextId);
}

document.getElementById("prevBtn").onclick = () => { if (idx > 0) { idx--; renderCurrent(true); } };
document.getElementById("nextBtn").onclick = () => { if (idx < visibleItems.length - 1) { idx++; renderCurrent(true); } };
document.getElementById("replayBtn").onclick = () => seekToClip();
document.getElementById("confirmPredBtn").onclick = () => { const it = currentItem(); if (it) submitDecision(it.predicted_action); };
filterBox.onchange = () => rebuildVisible(null);
rateSelect.onchange = () => { player.playbackRate = parseFloat(rateSelect.value) || 1.0; };
document.getElementById("exportCsvBtn").onclick = async () => {
  const res = await fetch("/api/export-csv", { method: "POST" });
  const data = await res.json();
  toast.textContent = res.ok ? `已导出 CSV: ${data.csv_path}` : `导出失败: ${data.error}`;
};

window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  const keyMap = Object.fromEntries((state?.key_actions || []).map(k => [k.key, k.action]));
  if (keyMap[e.key]) { e.preventDefault(); submitDecision(keyMap[e.key]); return; }
  if (e.key === "Enter") { e.preventDefault(); const it = currentItem(); if (it) submitDecision(it.predicted_action); }
  else if (e.key === " ") { e.preventDefault(); player.paused ? player.play() : player.pause(); }
  else if (e.key === "r" || e.key === "R") { e.preventDefault(); seekToClip(); }
  else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") { if (idx > 0) { idx--; renderCurrent(true); } }
  else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") { if (idx < visibleItems.length - 1) { idx++; renderCurrent(true); } }
  else if (e.key === "[") { startInput.value = Math.max(0, (parseFloat(startInput.value) || 0) - 0.2).toFixed(2); seekToClip(); }
  else if (e.key === "]") { startInput.value = ((parseFloat(startInput.value) || 0) + 0.2).toFixed(2); seekToClip(); }
});

fetch("/api/state").then(r => r.json()).then(data => {
  state = data;
  document.getElementById("videoName").textContent = state.video_name;
  filterBox.checked = state.only_needs_review;
  padInput.value = state.pad_seconds;
  rebuildVisible(null);
});
</script>
</body>
</html>
"""


def dispatch_request(
    store: ClipReviewStore,
    method: str,
    raw_path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Pure request dispatcher for the local clip reviewer HTTP endpoints."""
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
        if path == "/api/decision":
            try:
                parsed = json.loads(body.decode("utf-8"))
                decision = store.record_decision(
                    event_id=str(parsed["event_id"]),
                    action=str(parsed["action"]),
                    start_seconds=parsed.get("start_seconds"),
                    end_seconds=parsed.get("end_seconds"),
                    notes=str(parsed.get("notes", "")),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return json_response(int(HTTPStatus.BAD_REQUEST), {"error": str(exc)})
            return json_response(
                int(HTTPStatus.OK), {"decision": decision, "state": store.snapshot()}
            )
        if path == "/api/export-csv":
            csv_path = store.export_manifest_csv()
            return json_response(int(HTTPStatus.OK), {"csv_path": str(csv_path)})
        return json_response(int(HTTPStatus.NOT_FOUND), {"error": "not found"})

    return json_response(int(HTTPStatus.METHOD_NOT_ALLOWED), {"error": "method not allowed"})


def create_review_server(
    store: ClipReviewStore, *, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a local-only HTTP server with Range video streaming and review API."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_dispatched(self, method: str, body: bytes = b"") -> None:
            if method == "GET" and urlparse(self.path).path == "/video":
                self._stream_video()
                return
            status, resp_headers, data = dispatch_request(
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


def run_review_server(
    events_json_path: str | Path,
    *,
    video_path: str | Path | None = None,
    output_json: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    pad_seconds: float = 1.5,
    only_needs_review: bool = True,
    open_browser: bool = True,
) -> dict[str, object]:
    store = ClipReviewStore.load(
        events_json_path,
        video_path=video_path,
        output_json=output_json,
        pad_seconds=pad_seconds,
        only_needs_review=only_needs_review,
    )
    server = create_review_server(store, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"Spike-Trace clip reviewer running at {url} (Ctrl+C to stop)", flush=True)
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
        "output_json": str(store.output_json),
        "reviewed_count": len(store.decisions),
    }
