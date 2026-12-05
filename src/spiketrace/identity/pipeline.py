"""Sidecar player-identity pipeline: tracking -> OCR -> conflict check -> JSON export."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..domain import ActionEvent
from .events import apply_identity_assignments
from .models import (
    TARGET_TEAMS,
    IdentityAssignment,
    NumberObservation,
    NumberResolution,
)
from .numbers import aggregate_number_candidates
from .ocr import FrameOcrPrediction, JerseyNumberRecognizer, build_number_recognizer
from .tracker import (
    PureTrackSegment,
    TeamColorProfile,
    TrackedFrameObservation,
    YoloPoseTracker,
    select_top_ocr_frames,
)

IDENTITY_RESULTS_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class EvidenceFrameRecord:
    """Auditable per-frame OCR evidence saved into ``identity_results.json``."""

    frame_index: int
    timestamp_ms: int
    box_xyxy: tuple[float, float, float, float]
    view: str
    ocr_text: str
    ocr_number: str | None
    ocr_confidence: float
    ocr_source: str
    thumbnail_relpath: str | None = None


@dataclass(frozen=True, slots=True)
class TrackIdentityRecord:
    """Full auditable identity output for one track, including review routing."""

    assignment: IdentityAssignment
    resolution: NumberResolution
    review_status: str  # not_required | pending | confirmed | rejected
    review_reasons: tuple[str, ...]
    evidence_frames: tuple[EvidenceFrameRecord, ...]
    body_thumbnail_relpath: str | None = None
    frame_count: int = 0
    trajectory: tuple[tuple[int, float, float, float, float], ...] = ()


def _overlap_ms(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    return max(0, min(end_a, end_b) - max(start_a, start_b))


def resolve_concurrent_number_conflicts(
    assignments: Sequence[IdentityAssignment],
    *,
    min_overlap_ms: int = 300,
    dominance_margin: float = 0.25,
) -> tuple[list[IdentityAssignment], set[str]]:
    """Enforce on-court uniqueness for simultaneous target-team jersey numbers.

    If two confirmed target tracks overlap in time by at least ``min_overlap_ms``
    and claim the same jersey number, downgrade conflicting track(s) to
    ``candidate`` so duplicate identities never pollute downstream statistics.
    If one track has a clear confidence lead (``>= dominance_margin``), only the
    weaker track is downgraded; otherwise both are downgraded for human review.
    """
    items = list(assignments)
    conflicted_ids: set[str] = set()
    to_downgrade: set[int] = set()

    for i in range(len(items)):
        a = items[i]
        if not a.confirmed or a.team not in TARGET_TEAMS or a.number is None:
            continue
        for j in range(i + 1, len(items)):
            b = items[j]
            if not b.confirmed or b.team not in TARGET_TEAMS or b.number is None:
                continue
            if a.number != b.number:
                continue
            if _overlap_ms(a.start_ms, a.end_ms, b.start_ms, b.end_ms) < min_overlap_ms:
                continue
            diff = a.number_confidence - b.number_confidence
            if diff >= dominance_margin:
                to_downgrade.add(j)
                conflicted_ids.add(b.track_id)
            elif -diff >= dominance_margin:
                to_downgrade.add(i)
                conflicted_ids.add(a.track_id)
            else:
                to_downgrade.add(i)
                to_downgrade.add(j)
                conflicted_ids.add(a.track_id)
                conflicted_ids.add(b.track_id)

    resolved: list[IdentityAssignment] = []
    for idx, item in enumerate(items):
        if idx in to_downgrade:
            resolved.append(
                replace(
                    item,
                    identity_status="candidate",
                    number_status="candidate",
                )
            )
        else:
            resolved.append(item)
    return resolved, conflicted_ids


def _save_jpeg(crop_bgr: Any, path: Path) -> bool:
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return False
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90]))


def _dominant_visibility(frames: Sequence[TrackedFrameObservation]) -> str:
    if not frames:
        return "not_visible"
    views = [obs.view_hint for obs in frames]
    back_count = views.count("back")
    front_count = views.count("front")
    if back_count > 0 and front_count == 0:
        return "back_only"
    if front_count > 0 and back_count == 0:
        return "front_only"
    if back_count > 0 or front_count > 0:
        return "visible_clear"
    if "occluded" in views:
        return "occluded"
    return "not_visible"


def find_ocr_number_split_timestamps(
    frame_predictions: Sequence[tuple[int, FrameOcrPrediction]],
    *,
    high_conf_threshold: float = 0.78,
    min_run_votes: int = 2,
) -> list[int]:
    """Find split timestamps where a track cleanly transitions between two jersey numbers.

    Catches same-color teammate ID switches (where chroma-based splitting cannot
    separate two teammates wearing identical jerseys). Requires a clean transition
    between distinct high-confidence numbers without reverting back, avoiding
    false splits from transient single-frame truncation jitter (e.g. ``11->1->11``).
    """
    strong = sorted(
        [
            (ts, pred.number)
            for ts, pred in frame_predictions
            if pred.number is not None and pred.confidence >= high_conf_threshold
        ],
        key=lambda item: item[0],
    )
    if len(strong) < min_run_votes + 1:
        return []

    # Compress consecutive identical readings into runs: [(number, start_ts, end_ts, count)]
    runs: list[tuple[str, int, int, int]] = []
    for ts, num in strong:
        if runs and runs[-1][0] == num:
            prev_num, prev_start, _, prev_cnt = runs[-1]
            runs[-1] = (prev_num, prev_start, ts, prev_cnt + 1)
        else:
            runs.append((num, ts, ts, 1))

    if len(runs) < 2:
        return []

    # Keep only stable runs (>= min_run_votes) so single-frame truncation blips
    # like 11 -> 1 -> 11 never trigger a false track split.
    stable_runs = [run for run in runs if run[3] >= min_run_votes]
    if len(stable_runs) < 2:
        return []

    split_points: list[int] = []
    seen_numbers: set[str] = {stable_runs[0][0]}
    prev_run = stable_runs[0]
    for cur_run in stable_runs[1:]:
        prev_num, _, prev_end, _ = prev_run
        cur_num, cur_start, _, _ = cur_run
        if cur_num != prev_num and cur_num not in seen_numbers:
            split_points.append((prev_end + cur_start) // 2)
            seen_numbers.add(cur_num)
            prev_run = cur_run
    return split_points


def _split_segment_at_timestamps(
    seg: PureTrackSegment,
    split_timestamps: Sequence[int],
    *,
    min_observations: int = 4,
) -> list[PureTrackSegment]:
    if not split_timestamps:
        return [seg]
    buckets: list[list[TrackedFrameObservation]] = [[] for _ in range(len(split_timestamps) + 1)]
    for obs in seg.observations:
        idx = 0
        while idx < len(split_timestamps) and obs.timestamp_ms > split_timestamps[idx]:
            idx += 1
        buckets[idx].append(obs)
    non_empty = [b for b in buckets if len(b) >= min_observations]
    if len(non_empty) <= 1:
        return [seg]
    return [
        PureTrackSegment(
            track_id=f"{seg.track_id}_n{idx}",
            raw_track_id=seg.raw_track_id,
            split_index=seg.split_index * 10 + idx,
            court_side=seg.court_side,
            observations=bucket,
            jersey_hsv_median=seg.jersey_hsv_median,
            team=seg.team,
            team_confidence=seg.team_confidence,
        )
        for idx, bucket in enumerate(non_empty)
    ]


def resolve_track_identities(
    segments: Sequence[PureTrackSegment],
    recognizer: JerseyNumberRecognizer,
    *,
    target_team_key: str = "target",
    roster: Iterable[str] | None = None,
    min_confidence: float = 0.70,
    margin: float = 0.15,
    min_frame_confidence: float = 0.50,
    min_agreeing_frames: int = 2,
    single_frame_min_confidence: float = 0.85,
    max_ocr_frames: int = 8,
    enable_ocr_jump_split: bool = True,
    thumbnails_dir: Path | None = None,
    thumbnails_rel_root: Path | None = None,
) -> list[TrackIdentityRecord]:
    """Run top-K OCR + OCR-jump splitting + conservative aggregation + conflict check."""
    roster_tuple = None if roster is None else tuple(str(item) for item in roster)

    # Pass 1: run OCR on selected frames and split same-color teammate ID switches
    expanded_work: list[tuple[PureTrackSegment, list[tuple[TrackedFrameObservation, FrameOcrPrediction]]]] = []
    for seg in segments:
        top_frames = select_top_ocr_frames(seg.observations, max_frames=max_ocr_frames)
        cached_preds: list[tuple[TrackedFrameObservation, FrameOcrPrediction]] = []
        for obs in top_frames:
            assert obs.torso_crop_bgr is not None
            pred = recognizer.recognize(obs.torso_crop_bgr, view_hint=obs.view_hint)
            cached_preds.append((obs, pred))

        split_points = (
            find_ocr_number_split_timestamps([(obs.timestamp_ms, pred) for obs, pred in cached_preds])
            if enable_ocr_jump_split
            else []
        )
        sub_segments = _split_segment_at_timestamps(seg, split_points)
        if len(sub_segments) == 1:
            expanded_work.append((seg, cached_preds))
        else:
            for sub in sub_segments:
                sub_start, sub_end = sub.start_ms, sub.end_ms
                sub_preds = [
                    (obs, pred)
                    for obs, pred in cached_preds
                    if sub_start <= obs.timestamp_ms <= sub_end
                ]
                expanded_work.append((sub, sub_preds))

    draft_records: list[
        tuple[
            PureTrackSegment,
            IdentityAssignment,
            NumberResolution,
            list[str],
            tuple[EvidenceFrameRecord, ...],
            str | None,
        ]
    ] = []

    for seg, obs_preds in expanded_work:
        ocr_observations: list[NumberObservation] = []
        evidence_records: list[EvidenceFrameRecord] = []

        body_rel: str | None = None
        if thumbnails_dir is not None and seg.observations:
            mid_obs = seg.observations[len(seg.observations) // 2]
            body_path = thumbnails_dir / f"{seg.track_id}_body.jpg"
            if _save_jpeg(mid_obs.body_crop_bgr, body_path):
                body_rel = (
                    body_path.relative_to(thumbnails_rel_root).as_posix()
                    if thumbnails_rel_root is not None
                    else body_path.name
                )

        # Sort by quality score descending when picking top-3 torso thumbnails
        ranked_obs_preds = sorted(
            obs_preds, key=lambda pair: pair[0].ocr_quality_score, reverse=True
        )
        for idx, (obs, pred) in enumerate(ranked_obs_preds):
            vis_state = (
                "back_only"
                if obs.view_hint == "back"
                else ("front_only" if obs.view_hint == "front" else "visible_blurred")
            )
            if pred.number is not None:
                ocr_observations.append(
                    NumberObservation(
                        timestamp_ms=obs.timestamp_ms,
                        raw_text=pred.number,
                        confidence=pred.confidence,
                        visibility_state=vis_state,
                    )
                )

            thumb_rel: str | None = None
            if thumbnails_dir is not None and idx < 3:
                torso_path = thumbnails_dir / f"{seg.track_id}_torso_{idx}.jpg"
                if _save_jpeg(obs.torso_crop_bgr, torso_path):
                    thumb_rel = (
                        torso_path.relative_to(thumbnails_rel_root).as_posix()
                        if thumbnails_rel_root is not None
                        else torso_path.name
                    )

            evidence_records.append(
                EvidenceFrameRecord(
                    frame_index=obs.frame_index,
                    timestamp_ms=obs.timestamp_ms,
                    box_xyxy=obs.box_xyxy,
                    view=obs.view_hint,
                    ocr_text=pred.raw_text,
                    ocr_number=pred.number,
                    ocr_confidence=round(pred.confidence, 4),
                    ocr_source=pred.source,
                    thumbnail_relpath=thumb_rel,
                )
            )

        resolution = aggregate_number_candidates(
            ocr_observations,
            roster=roster_tuple,
            min_confidence=min_confidence,
            margin=margin,
            min_frame_confidence=min_frame_confidence,
            min_agreeing_frames=min_agreeing_frames,
            single_frame_min_confidence=single_frame_min_confidence,
        )
        visibility_state = _dominant_visibility([obs for obs, _ in ranked_obs_preds])

        reasons: list[str] = []
        if seg.team not in TARGET_TEAMS:
            reasons.append(f"team_{seg.team}")

        if resolution.status == "confirmed" and seg.team in TARGET_TEAMS:
            identity_status = "confirmed"
            identity_ref: str | None = f"{target_team_key}:{resolution.number}"
        elif resolution.status == "confirmed":
            identity_status = "candidate"
            identity_ref = None
            reasons.append("team_not_confirmed_target")
        elif resolution.status == "candidate":
            identity_status = "candidate"
            identity_ref = None
            reasons.append("number_candidates_conflicting_or_out_of_roster")
        else:
            identity_status = "unresolved"
            identity_ref = None
            reasons.append(f"number_{resolution.status}")

        end_ms = max(seg.end_ms, seg.start_ms + 1)
        assignment_conf = (
            min(seg.team_confidence, resolution.confidence)
            if seg.team_confidence > 0
            else resolution.confidence
        )
        assignment = IdentityAssignment(
            track_id=seg.track_id,
            start_ms=seg.start_ms,
            end_ms=end_ms,
            court_side=seg.court_side,
            team=seg.team,
            identity_ref=identity_ref,
            number=resolution.number,
            identity_status=identity_status,
            number_status=resolution.status,
            assignment_confidence=round(max(0.0, min(1.0, assignment_conf)), 4),
            number_confidence=round(resolution.confidence, 4),
            visibility_state=visibility_state,
        )
        draft_records.append(
            (seg, assignment, resolution, reasons, tuple(evidence_records), body_rel)
        )

    resolved_assignments, conflicted_ids = resolve_concurrent_number_conflicts(
        [item[1] for item in draft_records]
    )

    final_records: list[TrackIdentityRecord] = []
    for (seg, _, resolution, reasons, evidence_records, body_rel), final_assignment in zip(
        draft_records, resolved_assignments
    ):
        final_reasons = list(reasons)
        if final_assignment.track_id in conflicted_ids:
            final_reasons.append("same_number_conflict")
        if final_assignment.team in {"opponent", "out_of_scope"} or final_assignment.confirmed and not final_reasons:
            review_status = "not_required"
        else:
            review_status = "pending"

        final_records.append(
            TrackIdentityRecord(
                assignment=final_assignment,
                resolution=resolution,
                review_status=review_status,
                review_reasons=tuple(final_reasons),
                evidence_frames=evidence_records,
                body_thumbnail_relpath=body_rel,
                frame_count=seg.frame_count,
                trajectory=tuple(
                    (
                        obs.timestamp_ms,
                        round(obs.box_xyxy[0], 1),
                        round(obs.box_xyxy[1], 1),
                        round(obs.box_xyxy[2], 1),
                        round(obs.box_xyxy[3], 1),
                    )
                    for obs in seg.observations
                ),
            )
        )
    return final_records


def build_identity_results_payload(
    *,
    video_id: str,
    target_team: str,
    records: Sequence[TrackIdentityRecord],
    model_versions: dict[str, str],
    action_events: Sequence[ActionEvent] = (),
    run_id: str | None = None,
    split_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Serialize track identities, event joins, and review queue to contract JSON."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    resolved_run_id = run_id or f"identity-{timestamp}"

    assignments = [rec.assignment for rec in records]
    joined_events = apply_identity_assignments(action_events, assignments) if action_events else []
    event_assignments_payload: list[dict[str, Any]] = []
    for event in action_events:
        overlaps = [
            rec.assignment
            for rec in records
            if rec.assignment.start_ms < event.end_ms
            and rec.assignment.end_ms > event.start_ms
            and rec.assignment.confirmed
            and rec.assignment.team in TARGET_TEAMS
        ]
        if not overlaps:
            continue
        selected = max(overlaps, key=lambda item: (item.assignment_confidence, item.track_id))
        event_assignments_payload.append(
            {
                "event_id": event.event_id,
                "track_id": selected.track_id,
                "identity_ref": selected.identity_ref,
                "number": selected.number,
                "assignment_status": "confirmed" if len(overlaps) == 1 else "candidate",
                "overlap_ms": _overlap_ms(
                    event.start_ms, event.end_ms, selected.start_ms, selected.end_ms
                ),
                "assignment_confidence": selected.assignment_confidence,
                "evidence_track_ids": [item.track_id for item in overlaps],
                "multiple_plausible_tracks": len(overlaps) > 1,
            }
        )

    tracks_payload: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    for rec in records:
        a = rec.assignment
        track_entry = {
            "track_id": a.track_id,
            "start_ms": a.start_ms,
            "end_ms": a.end_ms,
            "frame_count": rec.frame_count,
            "court_side": a.court_side,
            "team": a.team,
            "identity_ref": a.identity_ref,
            "identity_status": a.identity_status,
            "number": a.number,
            "number_status": a.number_status,
            "number_confidence": a.number_confidence,
            "assignment_confidence": a.assignment_confidence,
            "visibility_state": a.visibility_state,
            "candidates": [
                {"number": cand, "score": round(score, 4)}
                for cand, score in rec.resolution.candidates
            ],
            "body_thumbnail": rec.body_thumbnail_relpath,
            "trajectory": [
                [ts, x1, y1, x2, y2] for ts, x1, y1, x2, y2 in rec.trajectory
            ],
            "evidence_frames": [
                {
                    "frame_index": ev.frame_index,
                    "timestamp_ms": ev.timestamp_ms,
                    "box_xyxy": [round(v, 2) for v in ev.box_xyxy],
                    "view": ev.view,
                    "ocr_text": ev.ocr_text,
                    "ocr_number": ev.ocr_number,
                    "ocr_confidence": ev.ocr_confidence,
                    "ocr_source": ev.ocr_source,
                    "thumbnail": ev.thumbnail_relpath,
                }
                for ev in rec.evidence_frames
            ],
            "review_status": rec.review_status,
            "review_reasons": list(rec.review_reasons),
            "model_versions": dict(model_versions),
        }
        tracks_payload.append(track_entry)
        if rec.review_status == "pending":
            review_queue.append(
                {
                    "track_id": a.track_id,
                    "start_ms": a.start_ms,
                    "end_ms": a.end_ms,
                    "team": a.team,
                    "suggested_number": (
                        rec.resolution.candidates[0][0] if rec.resolution.candidates else a.number
                    ),
                    "number_status": a.number_status,
                    "review_reasons": list(rec.review_reasons),
                    "body_thumbnail": rec.body_thumbnail_relpath,
                    "torso_thumbnails": [
                        ev.thumbnail_relpath
                        for ev in rec.evidence_frames
                        if ev.thumbnail_relpath is not None
                    ],
                }
            )

    target_tracks = [r for r in records if r.assignment.team in TARGET_TEAMS]
    confirmed_target = [r for r in target_tracks if r.assignment.confirmed]

    return {
        "format_version": IDENTITY_RESULTS_FORMAT_VERSION,
        "video_id": video_id,
        "run_id": resolved_run_id,
        "target_team": target_team,
        "model_versions": dict(model_versions),
        "summary": {
            "total_tracks": len(records),
            "target_tracks": len(target_tracks),
            "confirmed_target_tracks": len(confirmed_target),
            "confirmed_target_coverage": (
                round(len(confirmed_target) / len(target_tracks), 4) if target_tracks else 0.0
            ),
            "pending_review_count": len(review_queue),
            "joined_event_count": sum(1 for e in joined_events if e.player_number is not None),
            "split_stats": split_stats or {},
        },
        "tracks": tracks_payload,
        "event_assignments": event_assignments_payload,
        "review_queue": review_queue,
    }


def run_identity_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    start_seconds: float,
    end_seconds: float,
    pose_weights: str | Path,
    video_id: str | None = None,
    target_team: str = "target",
    court_side: str = "unknown",
    court_roi: tuple[int, int, int, int] | None = None,
    min_box_height: int = 48,
    frame_step: int = 2,
    roster: Iterable[str] | None = None,
    team_profile: TeamColorProfile | None = None,
    ocr_backend: str = "rapiddet_parseq",
    device: str = "cuda",
    action_events: Sequence[ActionEvent] = (),
    save_thumbnails: bool = True,
) -> dict[str, Any]:
    """Run pose tracking + purity split + OCR + JSON export on a video segment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = (out_dir / "thumbnails") if save_thumbnails else None

    tracker = YoloPoseTracker(pose_weights, device=device)
    recognizer = build_number_recognizer(ocr_backend, device=device)

    segments, split_stats = tracker.track_video_segment(
        video_path,
        start_seconds,
        end_seconds,
        court_side=court_side,
        court_roi=court_roi,
        min_box_height=min_box_height,
        frame_step=frame_step,
        team_profile=team_profile,
    )
    records = resolve_track_identities(
        segments,
        recognizer,
        target_team_key=target_team.lower(),
        roster=roster,
        thumbnails_dir=thumbs_dir,
        thumbnails_rel_root=out_dir if save_thumbnails else None,
    )
    resolved_video_id = video_id or Path(video_path).stem
    model_versions = {
        "detector": tracker.model_version,
        "tracker": "botsort-fixed-reid+chroma-purity-v1",
        "ocr": recognizer.model_version,
        "resolver": "aggregate-v3+ocr-jump-split+concurrent-uniqueness-v1",
    }
    payload = build_identity_results_payload(
        video_id=resolved_video_id,
        target_team=target_team,
        records=records,
        model_versions=model_versions,
        action_events=action_events,
        split_stats=split_stats,
    )
    target_json = out_dir / "identity_results.json"
    tmp_json = out_dir / ".identity_results.json.tmp"
    tmp_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(target_json)
    return payload
