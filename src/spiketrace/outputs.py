from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

from .constants import UNDERHAND_PASS_LABEL, UNDERHAND_PASS_SEMANTIC_LABELS
from .domain import ActionEvent, ActionWindow, VideoMetadata
from .events import seconds_to_milliseconds

EVENT_FIELDS = (
    "video_id",
    "event_id",
    "start_ms",
    "end_ms",
    "action",
    "confidence",
    "team_side",
    "player_number",
    "status",
    "model_version",
    "source",
)


def write_inference_outputs(
    output_dir: str | Path,
    *,
    metadata: VideoMetadata,
    model_version: str,
    events: Iterable[ActionEvent],
    windows: Iterable[ActionWindow],
    settings: dict[str, object],
    event_window_indices: dict[str, list[int]],
    event_triage: dict[str, dict[str, object]] | None = None,
    triage_summary: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    event_items = list(events)
    window_items = list(windows)
    _validate_event_window_indices(
        event_items,
        window_items,
        settings=settings,
        event_window_indices=event_window_indices,
        event_triage=event_triage,
    )

    json_path = destination / "events.json"
    csv_path = destination / "events.csv"
    serialized_events = []
    for event in event_items:
        item = event.to_dict() | {
            "source_window_indices": event_window_indices[event.event_id]
        }
        if event_triage is not None and event.event_id in event_triage:
            triage = event_triage[event.event_id]
            item["rally_index"] = triage["rally_index"]
            item["possession_touch_index"] = triage["possession_touch_index"]
            item["raw_action"] = triage["raw_action"]
            item["review_reasons"] = list(triage["review_reasons"])
        serialized_events.append(item)

    payload: dict[str, object] = {
        "format_version": 2,
        "video": metadata.to_dict(),
        "model_version": model_version,
        "settings": settings,
        "events": serialized_events,
        "windows": [
            {
                "window_index": window_index,
                "start_seconds": window.start_seconds,
                "end_seconds": window.end_seconds,
                "action": window.action,
                "confidence": window.confidence,
            }
            for window_index, window in enumerate(window_items)
        ],
    }
    if triage_summary is not None:
        payload["triage_summary"] = dict(triage_summary)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(event.to_dict() for event in event_items)

    return json_path, csv_path


def _window_action_matches_event(
    window_action: str,
    event_action: str,
    *,
    allow_underhand_reclassification: bool = False,
) -> bool:
    if window_action == event_action:
        return True
    if window_action == UNDERHAND_PASS_LABEL and event_action in {"receive", "dig"}:
        return True
    return bool(
        allow_underhand_reclassification
        and window_action in UNDERHAND_PASS_SEMANTIC_LABELS
        and event_action in UNDERHAND_PASS_SEMANTIC_LABELS
    )


def _validate_event_window_indices(
    events: list[ActionEvent],
    windows: list[ActionWindow],
    *,
    settings: dict[str, object],
    event_window_indices: dict[str, list[int]],
    event_triage: dict[str, dict[str, object]] | None = None,
) -> None:
    confidence_threshold = settings.get("confidence_threshold")
    if (
        not isinstance(confidence_threshold, (int, float))
        or isinstance(confidence_threshold, bool)
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError("settings must include a valid confidence_threshold.")

    event_ids = [event.event_id for event in events]
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("Event IDs must be unique.")
    if set(event_window_indices) != set(event_ids):
        raise ValueError("Each event must have exactly one provenance mapping.")

    assigned_indices: set[int] = set()
    for event in events:
        indices = event_window_indices[event.event_id]
        if not isinstance(indices, list) or not indices:
            raise ValueError("Each event provenance mapping must be a non-empty list.")
        if any(type(index) is not int for index in indices):
            raise ValueError("Window indices must be integers.")
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError("Window indices must be unique and increasing.")
        for index in indices:
            if not 0 <= index < len(windows):
                raise ValueError("Window index is out of range.")
            if index in assigned_indices:
                raise ValueError("A window may belong to only one event.")
            window = windows[index]
            triage_info = (
                event_triage.get(event.event_id) if event_triage is not None else None
            )
            allow_reclassified = bool(
                triage_info is not None and triage_info.get("reclassified")
            )
            if not _window_action_matches_event(
                window.action,
                event.action,
                allow_underhand_reclassification=allow_reclassified,
            ):
                raise ValueError("Provenance window action must match the event action.")
            if window.confidence < confidence_threshold:
                raise ValueError(
                    "Provenance window confidence must meet the configured threshold."
                )
            assigned_indices.add(index)
        member_windows = [windows[index] for index in indices]
        expected_start_ms = min(
            seconds_to_milliseconds(window.start_seconds)
            for window in member_windows
        )
        expected_end_ms = max(
            seconds_to_milliseconds(window.end_seconds) for window in member_windows
        )
        if event.start_ms != expected_start_ms or event.end_ms != expected_end_ms:
            raise ValueError("Event bounds must match the provenance windows.")
        expected_confidence = round(
            sum(window.confidence for window in member_windows) / len(member_windows),
            6,
        )
        if event.confidence != expected_confidence:
            raise ValueError(
                "Event confidence must equal the rounded mean of provenance windows."
            )
