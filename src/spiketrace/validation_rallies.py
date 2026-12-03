from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Literal

from .domain import VideoMetadata
from .errors import ValidationError, VideoError
from .validation_contract import (
    ValidationVideoBinding,
    canonical_json_bytes,
    sha256_file,
    write_new_bytes,
)
from .video import inspect_video, write_proxy_video


@dataclass(frozen=True, slots=True)
class RallyDetectionSettings:
    sample_seconds: float = 0.5
    motion_threshold: float = 12.0
    dead_ball_seconds: float = 2.0
    merge_gap_seconds: float = 1.0
    buffer_before_seconds: float = 3.0
    buffer_after_seconds: float = 3.0
    max_motion_threshold: float | None = None
    roi: tuple[int, int, int, int] | None = None


def fixed_camera_rally_settings(width: int, height: int) -> RallyDetectionSettings:
    """Band-pass court-ROI settings tuned for fixed-camera volleyball matches.

    Uses a lower court-motion threshold to detect active rallies while applying an
    upper cap (``max_motion_threshold``) and central court ROI to reject lens
    walk-bys, spectator movement along frame edges, and camera bumps.
    """
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ValidationError("video dimensions must be positive integers")
    x1 = int(width * 0.06)
    y1 = int(height * 0.18)
    x2 = int(width * 0.94)
    y2 = int(height * 0.85)
    return RallyDetectionSettings(
        sample_seconds=0.5,
        motion_threshold=2.0,
        max_motion_threshold=11.0,
        dead_ball_seconds=2.5,
        merge_gap_seconds=1.5,
        buffer_before_seconds=2.0,
        buffer_after_seconds=2.0,
        roi=(x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)),
    )


@dataclass(frozen=True, slots=True)
class RallySegment:
    segment_id: str
    source_segment_id: str | None
    set_index: int | None
    rally_id: str
    start_seconds: float
    end_seconds: float
    status: Literal["pending", "rally", "non_rally", "unusable"]
    team_side: Literal["near", "far"] | None
    crop: tuple[int, int, int, int] | None
    buffer_before_seconds: float
    buffer_after_seconds: float
    boundary_source: Literal["motion", "manual"]
    coverage_confirmed: bool
    all_c2_actions_checked: bool
    no_c2_action: bool | None


def detect_rally_candidates(video_path: str | Path, *, settings: RallyDetectionSettings) -> tuple[tuple[float, float], ...]:
    import cv2
    import numpy as np
    values = (settings.sample_seconds, settings.motion_threshold, settings.dead_ball_seconds, settings.merge_gap_seconds, settings.buffer_before_seconds, settings.buffer_after_seconds)
    if any(isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0 for v in values):
        raise ValidationError("detection settings are invalid")
    if settings.max_motion_threshold is not None and (
        isinstance(settings.max_motion_threshold, bool)
        or not math.isfinite(float(settings.max_motion_threshold))
        or float(settings.max_motion_threshold) <= float(settings.motion_threshold)
    ):
        raise ValidationError("max_motion_threshold must exceed motion_threshold")
    metadata = inspect_video(video_path)
    roi: tuple[int, int, int, int] | None = None
    if settings.roi is not None:
        if len(settings.roi) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in settings.roi):
            raise ValidationError("detection roi is invalid")
        rx1, ry1, rx2, ry2 = settings.roi
        if rx1 < 0 or ry1 < 0 or rx2 <= rx1 or ry2 <= ry1 or rx2 > metadata.width or ry2 > metadata.height:
            raise ValidationError("detection roi is out of frame bounds")
        roi = (rx1, ry1, rx2, ry2)
    source = str(Path(video_path).expanduser().resolve())
    capture = cv2.VideoCapture(source)
    pending_frame = None
    if sys.platform == "win32" and hasattr(cv2, "CAP_MSMF"):
        preferred = cv2.VideoCapture(source, cv2.CAP_MSMF)
        if preferred.isOpened() and preferred.grab():
            ok, frame = preferred.retrieve()
            if ok and frame is not None:
                capture.release()
                capture = preferred
                pending_frame = frame
            else:
                preferred.release()
        else:
            preferred.release()
    if not capture.isOpened():
        capture.release()
        raise VideoError(f"OpenCV could not open video: {video_path}")
    try:
        samples: list[tuple[float, float]] = []
        previous = None
        fps = float(metadata.fps)
        frame_index = 0
        next_sample_frame = 0
        while frame_index < metadata.frame_count:
            if pending_frame is not None:
                ok, frame = True, pending_frame
                pending_frame = None
            else:
                if not capture.grab():
                    break
                if frame_index < next_sample_frame:
                    frame_index += 1
                    continue
                ok, frame = capture.retrieve()
            sample_time = frame_index / fps
            next_sample_frame += max(1, round(settings.sample_seconds * fps))
            frame_index += 1
            if not ok or frame is None:
                continue
            region = frame[roi[1] : roi[3], roi[0] : roi[2]] if roi is not None else frame
            gray = cv2.cvtColor(cv2.resize(region, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            diff = float(np.mean(np.abs(gray - previous))) if previous is not None else 0.0
            samples.append((sample_time, diff))
            previous = gray
    finally:
        capture.release()
    active = [
        t
        for t, d in samples
        if d >= settings.motion_threshold
        and (settings.max_motion_threshold is None or d <= settings.max_motion_threshold)
    ]
    if not active:
        return ()
    runs: list[list[float]] = [[active[0], active[0] + settings.sample_seconds]]
    for t in active[1:]:
        if t - runs[-1][1] < settings.merge_gap_seconds:
            runs[-1][1] = t + settings.sample_seconds
        else:
            runs.append([t, t + settings.sample_seconds])
    finalized: list[tuple[float, float]] = []
    for start, end in runs:
        if finalized and start - finalized[-1][1] < settings.dead_ball_seconds:
            finalized[-1] = (finalized[-1][0], end)
        else:
            finalized.append((start, end))
    expanded: list[tuple[float, float]] = []
    for index, (start, end) in enumerate(finalized):
        buffered_start = max(0.0, start - settings.buffer_before_seconds)
        buffered_end = min(metadata.duration_seconds, end + settings.buffer_after_seconds)
        if expanded and buffered_start < expanded[-1][1]:
            boundary = (finalized[index - 1][1] + start) / 2.0
            expanded[-1] = (expanded[-1][0], boundary)
            buffered_start = boundary
        expanded.append((buffered_start, buffered_end))
    return tuple(expanded)


def _segment(segment_id: str, start: float, end: float, status: str, rally_id: str = "") -> RallySegment:
    return RallySegment(segment_id, None, None, rally_id, start, end, status, None, None, 0.0, 0.0, "motion", False, False, None)


def complete_coverage(candidates: Sequence[tuple[float, float]], *, duration_seconds: float, binding: ValidationVideoBinding, start_seconds: float = 0.0) -> tuple[RallySegment, ...]:
    if not math.isfinite(float(start_seconds)) or not math.isfinite(float(duration_seconds)) or start_seconds < 0 or duration_seconds <= start_seconds:
        raise ValidationError("duration_seconds is invalid")
    normalized = []
    try:
        iterator = iter(candidates)
    except TypeError as exc:
        raise ValidationError("candidate intervals are invalid") from exc
    for candidate in iterator:
        try:
            a, b = candidate
        except (TypeError, ValueError) as exc:
            raise ValidationError("candidate interval is invalid") from exc
        try: start, end = float(a), float(b)
        except (TypeError, ValueError) as exc: raise ValidationError("candidate interval is invalid") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValidationError("candidate interval is invalid")
        normalized.append((start, end))
    normalized.sort()
    previous = float(start_seconds)
    output: list[RallySegment] = []
    for rally_num, (start, end) in enumerate(normalized, start=1):
        if start < start_seconds or end <= start or end > duration_seconds:
            raise ValidationError("candidate interval is out of bounds")
        if start < previous:
            raise ValidationError("candidate intervals overlap")
        if start > previous:
            output.append(_segment(f"non-rally-{len(output)+1:06d}", previous, start, "non_rally"))
        output.append(_segment(f"rally-{rally_num:06d}", start, end, "rally", f"rally-{rally_num:06d}"))
        previous = end
    if previous < duration_seconds:
        output.append(_segment(f"non-rally-{len(output)+1:06d}", previous, duration_seconds, "non_rally"))
    return tuple(output)


def clip_candidate_intervals(candidates: Sequence[tuple[float, float]], *, start_seconds: float, end_seconds: float) -> tuple[tuple[float, float], ...]:
    try:
        window_start = float(start_seconds)
        window_end = float(end_seconds)
    except (TypeError, ValueError) as exc:
        raise ValidationError("candidate window is invalid") from exc
    if not math.isfinite(window_start) or not math.isfinite(window_end) or window_start < 0 or window_end <= window_start:
        raise ValidationError("candidate window is invalid")
    result: list[tuple[float, float]] = []
    for candidate in candidates:
        try:
            start, end = candidate
            start, end = float(start), float(end)
        except (TypeError, ValueError) as exc:
            raise ValidationError("candidate interval is invalid") from exc
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValidationError("candidate interval is invalid")
        clipped_start = max(start, window_start)
        clipped_end = min(end, window_end)
        if clipped_end > clipped_start:
            result.append((clipped_start, clipped_end))
    return tuple(result)


def split_candidate_intervals(candidates: Sequence[tuple[float, float]], *, boundaries: Sequence[float]) -> tuple[tuple[float, float], ...]:
    cuts = []
    for value in boundaries:
        try:
            boundary = float(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError("candidate boundary is invalid") from exc
        if not math.isfinite(boundary):
            raise ValidationError("candidate boundary is invalid")
        cuts.append(boundary)
    result: list[tuple[float, float]] = []
    for candidate in candidates:
        try:
            start, end = candidate
            start, end = float(start), float(end)
        except (TypeError, ValueError) as exc:
            raise ValidationError("candidate interval is invalid") from exc
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValidationError("candidate interval is invalid")
        points = [start, *(cut for cut in sorted(set(cuts)) if start < cut < end), end]
        result.extend((left, right) for left, right in pairwise(points) if right > left)
    return tuple(result)


def select_stratified_rally_subset(segments: Sequence[RallySegment], *, per_set: int = 12) -> tuple[RallySegment, ...]:
    if isinstance(per_set, bool) or not isinstance(per_set, int) or per_set <= 0:
        raise ValidationError("per_set must be a positive integer")
    groups: dict[int, dict[str, list[RallySegment]]] = {}
    for segment in segments:
        if segment.status != "rally":
            continue
        if not isinstance(segment.set_index, int) or not segment.rally_id:
            raise ValidationError("rally segment must have a set index and rally id")
        groups.setdefault(segment.set_index, {}).setdefault(segment.rally_id, []).append(segment)
    selected: set[tuple[int, str]] = set()
    for set_index, rally_groups in sorted(groups.items()):
        ordered = sorted(
            rally_groups.items(),
            key=lambda item: (min(part.start_seconds for part in item[1]), item[0]),
        )
        if len(ordered) < per_set:
            raise ValidationError(f"set {set_index} has fewer than {per_set} rallies")
        for slot in range(per_set):
            position = math.floor((slot + 0.5) * len(ordered) / per_set)
            selected.add((set_index, ordered[position][0]))
    return tuple(
        segment
        for segment in segments
        if segment.status == "rally" and (segment.set_index, segment.rally_id) in selected
    )


def build_stratified_match_blocks(
    set_intervals: Sequence[Mapping[str, object]],
    side_intervals: Sequence[Mapping[str, object]],
    *,
    metadata: VideoMetadata,
    blocks_per_set: int = 2,
    block_seconds: float = 60.0,
) -> tuple[RallySegment, ...]:
    """Create prediction-blind stratified continuous gameplay blocks across all sets."""
    if isinstance(blocks_per_set, bool) or not isinstance(blocks_per_set, int) or blocks_per_set <= 0:
        raise ValidationError("blocks_per_set must be a positive integer")
    if isinstance(block_seconds, bool) or not math.isfinite(float(block_seconds)) or float(block_seconds) <= 0:
        raise ValidationError("block_seconds must be a positive finite number")
    duration = float(block_seconds)
    raw_segments: list[RallySegment] = []
    block_num = 0
    for item in sorted(set_intervals, key=lambda entry: int(entry["set_index"])):
        set_index = int(item["set_index"])
        s_start = float(item["start_seconds"])
        s_end = float(item["end_seconds"])
        span = s_end - s_start
        if span < duration * blocks_per_set:
            raise ValidationError(f"set {set_index} is too short for {blocks_per_set} blocks of {duration}s")
        for slot in range(blocks_per_set):
            center = s_start + (slot + 0.5) * span / blocks_per_set
            b_start = max(s_start, min(round(center - duration / 2.0), s_end - duration))
            b_end = b_start + duration
            block_num += 1
            block_id = f"set-{set_index:02d}-block-{slot + 1:02d}"
            raw_segments.append(
                RallySegment(
                    segment_id=f"{block_id}-{block_num}",
                    source_segment_id=block_id,
                    set_index=set_index,
                    rally_id=block_id,
                    start_seconds=float(b_start),
                    end_seconds=float(b_end),
                    status="rally",
                    team_side=None,
                    crop=None,
                    buffer_before_seconds=0.0,
                    buffer_after_seconds=0.0,
                    boundary_source="manual",
                    coverage_confirmed=False,
                    all_c2_actions_checked=False,
                    no_c2_action=None,
                )
            )
    return apply_side_map(
        tuple(raw_segments),
        set_intervals=set_intervals,
        side_intervals=side_intervals,
        metadata=metadata,
    )


def apply_side_map(segments: Sequence[RallySegment], *, set_intervals: Sequence[Mapping[str, object]], side_intervals: Sequence[Mapping[str, object]], metadata: VideoMetadata) -> tuple[RallySegment, ...]:
    result: list[RallySegment] = []

    def interval(item: Mapping[str, object], *, label: str) -> tuple[float, float]:
        try:
            start = float(item["start_seconds"])
            end = float(item["end_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"{label} interval is malformed") from exc
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValidationError(f"{label} interval is malformed")
        return start, end

    def crop_value(value: object) -> tuple[int, int, int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValidationError("crop must contain four integer coordinates")
        if any(isinstance(part, bool) or not isinstance(part, int) for part in value):
            raise ValidationError("crop must contain four integer coordinates")
        return tuple(value)  # type: ignore[return-value]

    for segment in segments:
        if segment.status != "rally":
            result.append(segment); continue
        sets = []
        for candidate in set_intervals:
            start, end = interval(candidate, label="set")
            if start <= segment.start_seconds and end >= segment.end_seconds:
                sets.append((candidate, start, end))
        if len(sets) != 1:
            raise ValidationError(f"Expected exactly one set interval for {segment.segment_id}")
        set_item = sets[0][0]
        try:
            set_index_value = set_item["set_index"]
            if isinstance(set_index_value, bool):
                raise TypeError
            set_index = int(set_index_value)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("set_index is malformed") from exc
        matches = []
        for side in side_intervals:
            try:
                side_set = side.get("set_index", set_index)
                if isinstance(side_set, bool) or int(side_set) != set_index:
                    continue
            except (TypeError, ValueError) as exc:
                raise ValidationError("side interval set_index is malformed") from exc
            start, end = interval(side, label="side")
            if start < segment.end_seconds and end > segment.start_seconds:
                matches.append((side, start, end))
        matches.sort(key=lambda item: item[1])
        for left, right in pairwise(matches):
            if left[2] > right[1]:
                raise ValidationError("side intervals overlap")
        if not matches:
            raise ValidationError(f"No side interval for {segment.segment_id}")
        cursor = segment.start_seconds
        for side, side_start, side_end in matches:
            if side_start > cursor + 1e-9:
                raise ValidationError("side intervals do not cover rally")
            start, end = max(cursor, side_start), min(segment.end_seconds, side_end)
            if end <= start: continue
            if side.get("team_side") not in {"near", "far"}:
                raise ValidationError("team_side must be near or far")
            try:
                crop = crop_value(side["crop"])
            except (KeyError, TypeError) as exc:
                raise ValidationError("crop must contain four integer coordinates") from exc
            if len(crop) != 4 or crop[0] < 0 or crop[1] < 0 or crop[2] <= crop[0] or crop[3] <= crop[1] or crop[2] > metadata.width or crop[3] > metadata.height:
                raise ValidationError("crop exceeds video geometry")
            result.append(replace(segment, segment_id=f"{segment.segment_id}-{len(result)+1}", source_segment_id=segment.segment_id, set_index=set_index, start_seconds=start, end_seconds=end, team_side=side["team_side"], crop=crop, boundary_source="manual"))
            cursor = end
        if cursor < segment.end_seconds - 1e-9:
            raise ValidationError("side intervals do not cover rally")
    return tuple(result)


def validate_rally_queue(segments: Sequence[RallySegment], *, binding: ValidationVideoBinding, require_complete: bool = False) -> None:
    previous = 0.0
    for segment in segments:
        try:
            start = float(segment.start_seconds)
            end = float(segment.end_seconds)
        except (TypeError, ValueError) as exc:
            raise ValidationError("segment bounds are invalid") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValidationError("segment bounds are invalid")
        if segment.status not in {"pending", "rally", "non_rally", "unusable"} or segment.boundary_source not in {"motion", "manual"}:
            raise ValidationError("segment schema is invalid")
        if start < 0 or end <= start or end > binding.metadata.duration_seconds + 1e-9:
            raise ValidationError("segment bounds are invalid")
        if start < previous - 1e-9:
            raise ValidationError("segments overlap")
        previous = end
    if require_complete and (not segments or abs(float(segments[0].start_seconds)) > 1e-9 or abs(previous - binding.metadata.duration_seconds) > 1e-9 or any(abs(float(a.end_seconds) - float(b.start_seconds)) > 1e-9 for a, b in pairwise(segments))):
        raise ValidationError("queue coverage is incomplete")


def write_rally_queue(path: str | Path, *, binding: ValidationVideoBinding, segments: Sequence[RallySegment], set_intervals: Sequence[Mapping[str, object]], side_intervals: Sequence[Mapping[str, object]], settings: RallyDetectionSettings, code_sha: str) -> Path:
    validate_rally_queue(segments, binding=binding)
    payload = {"format_version": 1, "binding": {"match_id": binding.match_id, "video_path": binding.repo_video_path, "sha256": binding.sha256, "metadata": binding.metadata.to_dict()}, "settings": asdict(settings), "set_intervals": list(set_intervals), "side_intervals": list(side_intervals), "segments": [asdict(s) for s in segments], "code_sha": code_sha}
    destination = Path(path).expanduser().resolve(); write_new_bytes(destination, canonical_json_bytes(payload)); return destination


def load_rally_queue(path: str | Path, *, binding: ValidationVideoBinding) -> tuple[RallySegment, ...]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8")); frozen = data["binding"]
        if type(data.get("format_version")) is not int or data.get("format_version") != 1 or frozen["sha256"].lower() != binding.sha256.lower() or frozen["match_id"] != binding.match_id or frozen["video_path"] != binding.repo_video_path:
            raise ValidationError("Queue binding mismatch")
        expected = binding.metadata.to_dict()
        actual = frozen["metadata"]
        for key, value in expected.items():
            if key == "path": continue
            if abs(float(actual[key]) - float(value)) > 1e-6: raise ValidationError("Queue metadata mismatch")
        segments = []
        for item in data["segments"]:
            if not isinstance(item, dict) or not all(k in item for k in ("segment_id", "start_seconds", "end_seconds", "status", "boundary_source")):
                raise ValidationError("Invalid rally segment")
            if item["status"] not in {"pending", "rally", "non_rally", "unusable"} or item["boundary_source"] not in {"motion", "manual"}:
                raise ValidationError("Invalid rally segment")
            crop = item.get("crop")
            if crop is not None and (not isinstance(crop, (list, tuple)) or len(crop) != 4):
                raise ValidationError("Invalid rally segment crop")
            segments.append(RallySegment(**{**item, "crop": tuple(crop) if crop is not None else None}))
        result = tuple(segments)
        validate_rally_queue(result, binding=binding)
        return result
    except ValidationError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValidationError("Invalid rally queue") from exc


def write_rally_proxies(queue: Sequence[RallySegment], output_dir: str | Path, *, video_root: str | Path | None = None, repo_root: str | Path, binding: ValidationVideoBinding | None = None, output_fps: float = 15.0, max_width: int = 960) -> dict[str, object]:
    output = Path(output_dir).expanduser().resolve()
    if output.exists(): raise ValidationError(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    clips = output / "clips"; clips.mkdir()
    manifest: list[dict[str, object]] = []
    try:
        if binding is None:
            raise ValidationError("binding is required for proxy generation")
        root = Path(video_root).expanduser().resolve() if video_root is not None else binding.video_root.resolve()
        source = (root / binding.repo_video_path).resolve()
        if not source.is_file() or source != binding.video_path.resolve():
            raise ValidationError("Bound source video does not match explicit video_root")
        if sha256_file(source) != binding.sha256:
            raise ValidationError("Bound source video SHA-256 mismatch")
        for segment in queue:
            if segment.status not in {"pending", "rally"}: continue
            destination = clips / f"{segment.segment_id}.mp4"
            write_proxy_video(source, destination, segment.start_seconds, segment.end_seconds, output_fps=output_fps, max_width=max_width, codec="mp4v")
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            manifest.append({"segment_id": segment.segment_id, "path": f"clips/{destination.name}", "sha256": digest, "start_seconds": segment.start_seconds, "end_seconds": segment.end_seconds})
        payload = {"format_version": 1, "proxies": manifest}
        write_new_bytes(output / "proxy-manifest.json", canonical_json_bytes(payload))
        return payload
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
