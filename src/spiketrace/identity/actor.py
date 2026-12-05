"""VballNet ball trajectory + 2D Pose primary-actor attribution for volleyball events.

Disambiguates simultaneous confirmed player tracks during an action event (or
links a ``BallContact``'s ``player_bbox_xyxy``) using:
1. Fused multi-model ball trajectory (``VballNetV4c`` / ``VballNetGridV2b`` / ``RAVEL-VB-013``).
2. Gravity-subtracted ball velocity impulse (contact inflection points).
3. Normalized distance from the ball to each player's 2D Pose upper-body keypoints
   (wrists, elbows, shoulders, head) and bounding box.
4. Optional RAVEL-VB-013 per-player touch probability matched by IoU.
5. Gentle action-specific pose priors (jump/raised arms for attack/block/set;
   endline position for serve) that break ties without overriding clear ball contact.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..ball_pose import BallPoseSegmentCache, fuse_ball_tracks
from ..contacts import BallContact, _player_ball_distance_norm, fit_ball_velocity
from ..domain import ActionEvent
from .models import TARGET_TEAMS, IdentityAssignment
from .review import apply_identity_reviews

# COCO-17 keypoint indices
_KP_L_SHOULDER = 5
_KP_R_SHOULDER = 6
_KP_L_WRIST = 9
_KP_R_WRIST = 10


@dataclass(frozen=True, slots=True)
class TrackBoxSample:
    """Single timestamped bounding box along a tracked player's trajectory."""

    timestamp_ms: int
    box_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class TrackSpatialHistory:
    """Authoritative identity assignment paired with per-frame player boxes."""

    track_id: str
    assignment: IdentityAssignment
    samples: tuple[TrackBoxSample, ...]

    def box_near(
        self, timestamp_ms: int, *, max_delta_ms: int = 120
    ) -> tuple[float, float, float, float] | None:
        """Return the closest bounding box within ``max_delta_ms``, interpolating if bracketed."""
        if not self.samples:
            return None
        # Binary search for insertion index
        lo, hi = 0, len(self.samples)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.samples[mid].timestamp_ms < timestamp_ms:
                lo = mid + 1
            else:
                hi = mid

        # Check exact or bracketed linear interpolation
        if lo < len(self.samples) and self.samples[lo].timestamp_ms == timestamp_ms:
            return self.samples[lo].box_xyxy
        if 0 < lo < len(self.samples):
            left = self.samples[lo - 1]
            right = self.samples[lo]
            span = right.timestamp_ms - left.timestamp_ms
            if 0 < span <= max_delta_ms * 2:
                alpha = (timestamp_ms - left.timestamp_ms) / span
                return tuple(
                    (1.0 - alpha) * a + alpha * b
                    for a, b in zip(left.box_xyxy, right.box_xyxy)
                )  # type: ignore[return-value]

        best: TrackBoxSample | None = None
        best_dt = max_delta_ms + 1
        for cand_idx in (lo - 1, lo):
            if 0 <= cand_idx < len(self.samples):
                dt = abs(self.samples[cand_idx].timestamp_ms - timestamp_ms)
                if dt < best_dt:
                    best_dt = dt
                    best = self.samples[cand_idx]
        return best.box_xyxy if best is not None and best_dt <= max_delta_ms else None


@dataclass(frozen=True, slots=True)
class ActorCandidateScore:
    """Per-player spatial-physical contact score inside an action event."""

    track_id: str
    identity_ref: str | None
    player_number: str | None
    score: float
    min_ball_dist_norm: float
    peak_dv_px_per_sec: float
    ravel_touch_prob: float
    best_timestamp_ms: int
    best_ball_xy: tuple[float, float] | None
    best_player_box: tuple[float, float, float, float] | None
    pose_bonus: float = 1.0


@dataclass(frozen=True, slots=True)
class PrimaryActorAssignment:
    """Resolved primary actor for one action event or ball contact."""

    event_id: str
    action: str
    start_ms: int
    end_ms: int
    status: str  # confirmed | ambiguous | unresolved
    selected_track_id: str | None
    identity_ref: str | None
    player_number: str | None
    confidence: float
    best_timestamp_ms: int | None
    best_ball_xy: tuple[float, float] | None
    best_player_box: tuple[float, float, float, float] | None
    candidates: tuple[ActorCandidateScore, ...]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "action": self.action,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "status": self.status,
            "selected_track_id": self.selected_track_id,
            "identity_ref": self.identity_ref,
            "player_number": self.player_number,
            "confidence": round(self.confidence, 4),
            "best_timestamp_ms": self.best_timestamp_ms,
            "best_ball_xy": (
                [round(self.best_ball_xy[0], 1), round(self.best_ball_xy[1], 1)]
                if self.best_ball_xy is not None
                else None
            ),
            "best_player_box": (
                [round(v, 1) for v in self.best_player_box]
                if self.best_player_box is not None
                else None
            ),
            "reason": self.reason,
            "candidates": [
                {
                    "track_id": c.track_id,
                    "identity_ref": c.identity_ref,
                    "player_number": c.player_number,
                    "score": round(c.score, 4),
                    "min_ball_dist_norm": round(c.min_ball_dist_norm, 4),
                    "peak_dv_px_per_sec": round(c.peak_dv_px_per_sec, 1),
                    "ravel_touch_prob": round(c.ravel_touch_prob, 4),
                    "best_timestamp_ms": c.best_timestamp_ms,
                    "pose_bonus": round(c.pose_bonus, 3),
                }
                for c in self.candidates
            ],
        }


def box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def load_spatial_tracks_from_results(
    results_payload: Mapping[str, Any],
    reviews_payload: Mapping[str, Any] | None = None,
) -> list[TrackSpatialHistory]:
    """Build ``TrackSpatialHistory`` list from ``identity_results.json`` (+ optional reviews)."""
    merged_assignments = apply_identity_reviews(
        results_payload,
        reviews_payload if reviews_payload is not None else {"decisions": {}},
    )
    by_id = {a.track_id: a for a in merged_assignments}
    spatial_tracks: list[TrackSpatialHistory] = []

    for track in results_payload.get("tracks", []):
        tid = str(track["track_id"])
        assignment = by_id.get(tid)
        if assignment is None:
            continue
        samples: list[TrackBoxSample] = []
        raw_traj = track.get("trajectory")
        if isinstance(raw_traj, list) and raw_traj:
            for item in raw_traj:
                if len(item) == 5:
                    samples.append(
                        TrackBoxSample(
                            timestamp_ms=int(item[0]),
                            box_xyxy=(
                                float(item[1]),
                                float(item[2]),
                                float(item[3]),
                                float(item[4]),
                            ),
                        )
                    )
        else:
            for ev in track.get("evidence_frames", []):
                box = ev.get("box_xyxy")
                if isinstance(box, list) and len(box) == 4:
                    samples.append(
                        TrackBoxSample(
                            timestamp_ms=int(ev["timestamp_ms"]),
                            box_xyxy=(
                                float(box[0]),
                                float(box[1]),
                                float(box[2]),
                                float(box[3]),
                            ),
                        )
                    )
        samples.sort(key=lambda s: s.timestamp_ms)
        spatial_tracks.append(
            TrackSpatialHistory(
                track_id=tid,
                assignment=assignment,
                samples=tuple(samples),
            )
        )
    return spatial_tracks


def match_contact_to_track(
    contact: BallContact,
    tracks: Sequence[TrackSpatialHistory],
    *,
    event_id: str = "",
    action: str = "contact",
    max_time_diff_ms: int = 150,
    min_iou: float = 0.25,
    min_margin_iou: float = 0.10,
) -> PrimaryActorAssignment:
    """Link a ``BallContact``'s ``player_bbox_xyxy`` directly to a confirmed identity track."""
    ts_ms = round(contact.timestamp_seconds * 1000.0)
    resolved_event_id = event_id or f"contact_{contact.frame_index}"

    best_per_number: dict[str, ActorCandidateScore] = {}
    for trk in tracks:
        a = trk.assignment
        if not a.confirmed or a.team not in TARGET_TEAMS or a.number is None:
            continue
        tbox = trk.box_near(ts_ms, max_delta_ms=max_time_diff_ms)
        if tbox is None:
            continue
        iou = box_iou(contact.player_bbox_xyxy, tbox)
        if iou < min_iou:
            continue
        cand = ActorCandidateScore(
            track_id=trk.track_id,
            identity_ref=a.identity_ref,
            player_number=a.number,
            score=iou,
            min_ball_dist_norm=contact.ball_player_dist_norm,
            peak_dv_px_per_sec=contact.dv_px_per_sec,
            ravel_touch_prob=contact.ravel_touch_prob,
            best_timestamp_ms=ts_ms,
            best_ball_xy=contact.ball_xy,
            best_player_box=tbox,
        )
        prev = best_per_number.get(a.number)
        if prev is None or cand.score > prev.score:
            best_per_number[a.number] = cand

    ranked = tuple(sorted(best_per_number.values(), key=lambda c: (-c.score, c.track_id)))
    if not ranked:
        return PrimaryActorAssignment(
            event_id=resolved_event_id,
            action=action,
            start_ms=ts_ms,
            end_ms=ts_ms + 1,
            status="unresolved",
            selected_track_id=None,
            identity_ref=None,
            player_number=None,
            confidence=0.0,
            best_timestamp_ms=ts_ms,
            best_ball_xy=contact.ball_xy,
            best_player_box=contact.player_bbox_xyxy,
            candidates=(),
            reason="no_confirmed_track_matched_contact_box",
        )

    winner = ranked[0]
    if len(ranked) > 1 and winner.score - ranked[1].score < min_margin_iou:
        return PrimaryActorAssignment(
            event_id=resolved_event_id,
            action=action,
            start_ms=ts_ms,
            end_ms=ts_ms + 1,
            status="ambiguous",
            selected_track_id=None,
            identity_ref=None,
            player_number=None,
            confidence=winner.score,
            best_timestamp_ms=ts_ms,
            best_ball_xy=contact.ball_xy,
            best_player_box=winner.best_player_box,
            candidates=ranked,
            reason="contact_box_overlaps_multiple_tracks",
        )

    return PrimaryActorAssignment(
        event_id=resolved_event_id,
        action=action,
        start_ms=ts_ms,
        end_ms=ts_ms + 1,
        status="confirmed",
        selected_track_id=winner.track_id,
        identity_ref=winner.identity_ref,
        player_number=winner.player_number,
        confidence=min(1.0, winner.score),
        best_timestamp_ms=ts_ms,
        best_ball_xy=contact.ball_xy,
        best_player_box=winner.best_player_box,
        candidates=ranked,
        reason="contact_box_iou_match",
    )


def _match_pose_keypoints(
    track_box: tuple[float, float, float, float],
    pose_boxes_frame: np.ndarray,
    pose_kpts_frame: np.ndarray,
    *,
    min_iou: float = 0.25,
) -> np.ndarray | None:
    best_iou = min_iou
    best_kpts: np.ndarray | None = None
    for m in range(pose_boxes_frame.shape[0]):
        if float(pose_boxes_frame[m, 4]) < 0.20:
            continue
        pbox = (
            float(pose_boxes_frame[m, 0]),
            float(pose_boxes_frame[m, 1]),
            float(pose_boxes_frame[m, 2]),
            float(pose_boxes_frame[m, 3]),
        )
        iou = box_iou(track_box, pbox)
        if iou > best_iou:
            best_iou = iou
            best_kpts = pose_kpts_frame[m]
    return best_kpts


def _match_ravel_touch_prob(
    track_box: tuple[float, float, float, float],
    ravel_frame: np.ndarray,
    *,
    min_iou: float = 0.25,
) -> float:
    best_tp = 0.0
    for q in range(ravel_frame.shape[0]):
        if float(ravel_frame[q, 4]) < 0.25:
            continue
        rbox = (
            float(ravel_frame[q, 0]),
            float(ravel_frame[q, 1]),
            float(ravel_frame[q, 2]),
            float(ravel_frame[q, 3]),
        )
        if box_iou(track_box, rbox) >= min_iou:
            best_tp = max(best_tp, float(ravel_frame[q, 5]))
    return best_tp


def _action_pose_bonus(
    action: str,
    track_box: tuple[float, float, float, float],
    kpts: np.ndarray | None,
    *,
    all_peer_boxes: Sequence[tuple[float, float, float, float]],
    court_side: str,
) -> float:
    """Compute a gentle [1.0, 1.20] action-specific pose tie-breaker."""
    bonus = 1.0
    if kpts is not None and action in {"attack", "block", "set"}:
        l_sh, r_sh = kpts[_KP_L_SHOULDER], kpts[_KP_R_SHOULDER]
        l_wr, r_wr = kpts[_KP_L_WRIST], kpts[_KP_R_WRIST]
        sh_ys = [float(p[1]) for p in (l_sh, r_sh) if float(p[2]) >= 0.25]
        wr_ys = [float(p[1]) for p in (l_wr, r_wr) if float(p[2]) >= 0.25]
        if sh_ys and wr_ys and min(wr_ys) < min(sh_ys):
            bonus += 0.12

    if all_peer_boxes and action == "serve":
        # Server stands deepest toward the endline (largest y2 on near court, smallest y2 on far)
        my_y2 = track_box[3]
        peer_y2s = [b[3] for b in all_peer_boxes]
        if (
            (court_side == "near" and my_y2 >= max(peer_y2s) - 10.0)
            or (court_side == "far" and my_y2 <= min(peer_y2s) + 10.0)
        ):
            bonus += 0.15
    elif all_peer_boxes and action in {"attack", "block"}:
        # Highest jump / net-top reach (smallest y1)
        my_y1 = track_box[1]
        peer_y1s = [b[1] for b in all_peer_boxes]
        if my_y1 <= min(peer_y1s) + 15.0:
            bonus += 0.08

    return min(bonus, 1.25)


def _estimate_local_dv_px(
    xy_norm: np.ndarray,
    ball_tid: np.ndarray,
    frame_index: int,
    *,
    fps: float,
    h_f: float,
    window_frames: int,
    gravity_vec: np.ndarray,
) -> float:
    """Estimate gravity-subtracted ball velocity impulse even across sharp bounce track splits.

    First tries ``fit_ball_velocity`` along the same smooth ball track. If a violent
    dig/spike/block splits ``ball_tid`` right at the contact frame, falls back to
    fitting pre/post velocities on adjacent valid ball segments within 3 frames.
    """
    n = len(xy_norm)
    v_pre = fit_ball_velocity(
        xy_norm, ball_tid, frame_index, -1, fps=fps, window_frames=window_frames, min_points=2
    )
    v_post = fit_ball_velocity(
        xy_norm, ball_tid, frame_index, +1, fps=fps, window_frames=window_frames, min_points=2
    )

    if v_pre is None:
        for back in range(1, 4):
            j = frame_index - back
            if j >= 0 and int(ball_tid[j]) >= 0:
                v_pre = fit_ball_velocity(
                    xy_norm, ball_tid, j, -1, fps=fps, window_frames=window_frames, min_points=2
                )
                if v_pre is not None:
                    break
    if v_post is None:
        for fwd in range(1, 4):
            j = frame_index + fwd
            if j < n and int(ball_tid[j]) >= 0:
                v_post = fit_ball_velocity(
                    xy_norm, ball_tid, j, +1, fps=fps, window_frames=window_frames, min_points=2
                )
                if v_post is not None:
                    break

    if v_pre is None or v_post is None:
        return 0.0
    return float(np.linalg.norm((v_post - v_pre) - gravity_vec)) * h_f


def _passes_action_vertical_zone(
    action: str,
    by_px: float,
    track_box: tuple[float, float, float, float],
) -> bool:
    """Reject physically impossible contact heights (e.g. a block/attack at floor/shoe level)."""
    if action not in {"block", "attack"}:
        return True
    y1, y2 = track_box[1], track_box[3]
    ph = max(y2 - y1, 35.0)
    # Block and attack contacts happen in the upper body / above waist, never at shoe/floor bounce
    return by_px <= y1 + 0.58 * ph


def resolve_primary_actors_for_events(
    events: Sequence[ActionEvent],
    tracks: Sequence[TrackSpatialHistory],
    ball_pose_cache: BallPoseSegmentCache,
    *,
    pad_ms: int = 150,
    max_ball_dist_norm: float = 0.70,
    min_winner_score: float = 0.35,
    min_winner_ratio: float = 1.18,
    velocity_window_frames: int = 4,
    gravity_norm_per_sec2: float = 0.50,
) -> list[PrimaryActorAssignment]:
    """Resolve the exact acting player for each ``ActionEvent`` using VballNet + Pose.

    Reuses ``fuse_ball_tracks``, ``fit_ball_velocity``, and ``_player_ball_distance_norm``
    from ``ball_pose.py`` and ``contacts.py``. Never modifies ``ActionEvent`` labels or
    time boundaries; refuses to guess when the ball never approaches any confirmed track
    or when two teammates tie closely at the contact frame.
    """
    n = ball_pose_cache.num_frames
    if n == 0:
        return [
            PrimaryActorAssignment(
                event_id=evt.event_id,
                action=evt.action,
                start_ms=evt.start_ms,
                end_ms=evt.end_ms,
                status="unresolved",
                selected_track_id=None,
                identity_ref=None,
                player_number=None,
                confidence=0.0,
                best_timestamp_ms=None,
                best_ball_xy=None,
                best_player_box=None,
                candidates=(),
                reason="empty_ball_pose_cache",
            )
            for evt in events
        ]

    w_f = float(ball_pose_cache.video_width)
    h_f = float(ball_pose_cache.video_height)
    has_v4c = bool(np.any(ball_pose_cache.ball_v4c[:, 2] > 0))
    has_grid = bool(np.any(ball_pose_cache.ball_grid[:, 2] > 0))
    has_ravel_ball = bool(np.any(ball_pose_cache.ball_ravel[:, 2] > 0))
    if has_v4c or has_grid or has_ravel_ball:
        xy_norm, ball_tid = fuse_ball_tracks(
            video_width=ball_pose_cache.video_width,
            video_height=ball_pose_cache.video_height,
            ball_v4c=ball_pose_cache.ball_v4c if has_v4c else None,
            ball_grid=ball_pose_cache.ball_grid if has_grid else None,
            ball_ravel=ball_pose_cache.ball_ravel if has_ravel_ball else None,
            min_track_points=3,
        )
    else:
        xy_norm = np.full((n, 2), np.nan, dtype=np.float32)
        ball_tid = np.full(n, -1, dtype=np.int32)

    has_ravel_touch = bool(np.any(ball_pose_cache.ravel_players[:, :, 5] > 0.0))
    timestamps_ms = np.rint(ball_pose_cache.timestamps * 1000.0).astype(np.int64)

    # Precompute gravity-subtracted ball velocity impulse dv_px per frame (including across bounce splits)
    dv_px_arr = np.zeros(n, dtype=np.float32)
    dt_mid = velocity_window_frames / max(ball_pose_cache.eff_fps, 1.0)
    gravity_vec = np.array([0.0, gravity_norm_per_sec2 * dt_mid], dtype=np.float64)
    for fi in range(1, n - 1):
        if math.isnan(float(xy_norm[fi, 0])):
            continue
        dv_px_arr[fi] = _estimate_local_dv_px(
            xy_norm,
            ball_tid,
            fi,
            fps=ball_pose_cache.eff_fps,
            h_f=h_f,
            window_frames=velocity_window_frames,
            gravity_vec=gravity_vec,
        )

    confirmed_tracks = [
        trk
        for trk in tracks
        if trk.assignment.confirmed
        and trk.assignment.team in TARGET_TEAMS
        and trk.assignment.number is not None
    ]

    results: list[PrimaryActorAssignment] = []
    for evt in events:
        win_start = evt.start_ms - pad_ms
        win_end = evt.end_ms + pad_ms
        frame_idxs = np.where((timestamps_ms >= win_start) & (timestamps_ms <= win_end))[0]

        overlapping_tracks = [
            trk
            for trk in confirmed_tracks
            if trk.assignment.start_ms <= win_end and trk.assignment.end_ms >= win_start
        ]
        if not overlapping_tracks:
            results.append(
                PrimaryActorAssignment(
                    event_id=evt.event_id,
                    action=evt.action,
                    start_ms=evt.start_ms,
                    end_ms=evt.end_ms,
                    status="unresolved",
                    selected_track_id=None,
                    identity_ref=None,
                    player_number=None,
                    confidence=0.0,
                    best_timestamp_ms=None,
                    best_ball_xy=None,
                    best_player_box=None,
                    candidates=(),
                    reason="no_confirmed_target_track_overlapping",
                )
            )
            continue

        if len(frame_idxs) == 0:
            results.append(
                PrimaryActorAssignment(
                    event_id=evt.event_id,
                    action=evt.action,
                    start_ms=evt.start_ms,
                    end_ms=evt.end_ms,
                    status="unresolved",
                    selected_track_id=None,
                    identity_ref=None,
                    player_number=None,
                    confidence=0.0,
                    best_timestamp_ms=None,
                    best_ball_xy=None,
                    best_player_box=None,
                    candidates=(),
                    reason="event_outside_ball_pose_cache_span",
                )
            )
            continue

        best_per_number: dict[str, ActorCandidateScore] = {}
        any_ball_in_window = any(
            not math.isnan(float(xy_norm[int(fi), 0])) for fi in frame_idxs
        )

        for fi_np in frame_idxs:
            fi = int(fi_np)
            ts_ms = int(timestamps_ms[fi])
            bx_norm = float(xy_norm[fi, 0])
            by_norm = float(xy_norm[fi, 1])
            has_ball = not (math.isnan(bx_norm) or math.isnan(by_norm))
            bx_px = bx_norm * w_f if has_ball else 0.0
            by_px = by_norm * h_f if has_ball else 0.0
            dv_px = float(dv_px_arr[fi])

            # Slightly prefer frames inside the core [start_ms, end_ms] over padding edges
            in_core = evt.start_ms <= ts_ms <= evt.end_ms
            time_weight = 1.0 if in_core else 0.78

            pfi = min(fi // max(ball_pose_cache.pose_stride, 1), len(ball_pose_cache.pose_boxes) - 1)
            pose_boxes_f = ball_pose_cache.pose_boxes[pfi]
            pose_kpts_f = ball_pose_cache.pose_kpts[pfi]

            active_boxes: list[tuple[TrackSpatialHistory, tuple[float, float, float, float]]] = []
            for trk in overlapping_tracks:
                tbox = trk.box_near(ts_ms, max_delta_ms=140)
                if tbox is not None:
                    active_boxes.append((trk, tbox))
            peer_boxes = [box for _, box in active_boxes]

            for trk, tbox in active_boxes:
                kpts = _match_pose_keypoints(tbox, pose_boxes_f, pose_kpts_f)
                ravel_tp = (
                    _match_ravel_touch_prob(tbox, ball_pose_cache.ravel_players[fi])
                    if has_ravel_touch
                    else 0.0
                )

                if has_ball:
                    if not _passes_action_vertical_zone(evt.action, by_px, tbox):
                        continue
                    kpts_arr = (
                        kpts if kpts is not None else np.zeros((17, 3), dtype=np.float32)
                    )
                    dn = _player_ball_distance_norm(
                        bx_px, by_px, np.asarray(tbox, dtype=np.float32), kpts_arr
                    )
                    prox_score = math.exp(-dn / 0.45)
                else:
                    dn = 99.0
                    prox_score = 0.0

                if not has_ball and ravel_tp < 0.35:
                    continue

                impulse_mult = 1.0 + 0.85 * min(dv_px / 500.0, 2.2)
                ravel_mult = 1.0 + 0.90 * ravel_tp
                pose_bonus = _action_pose_bonus(
                    evt.action,
                    tbox,
                    kpts,
                    all_peer_boxes=peer_boxes,
                    court_side=trk.assignment.court_side,
                )
                base_signal = prox_score if has_ball else (0.55 * ravel_tp)
                frame_score = base_signal * impulse_mult * ravel_mult * pose_bonus * time_weight

                num = trk.assignment.number
                assert num is not None
                prev = best_per_number.get(num)
                if prev is None or frame_score > prev.score:
                    best_per_number[num] = ActorCandidateScore(
                        track_id=trk.track_id,
                        identity_ref=trk.assignment.identity_ref,
                        player_number=num,
                        score=frame_score,
                        min_ball_dist_norm=dn,
                        peak_dv_px_per_sec=dv_px,
                        ravel_touch_prob=ravel_tp,
                        best_timestamp_ms=ts_ms,
                        best_ball_xy=(bx_px, by_px) if has_ball else None,
                        best_player_box=tbox,
                        pose_bonus=pose_bonus,
                    )

        ranked = tuple(
            sorted(best_per_number.values(), key=lambda c: (-c.score, c.min_ball_dist_norm, c.track_id))
        )
        if not ranked:
            reason = (
                "no_ball_detected_in_event_window"
                if not any_ball_in_window
                else "no_spatial_contact_signal"
            )
            results.append(
                PrimaryActorAssignment(
                    event_id=evt.event_id,
                    action=evt.action,
                    start_ms=evt.start_ms,
                    end_ms=evt.end_ms,
                    status="unresolved",
                    selected_track_id=None,
                    identity_ref=None,
                    player_number=None,
                    confidence=0.0,
                    best_timestamp_ms=None,
                    best_ball_xy=None,
                    best_player_box=None,
                    candidates=(),
                    reason=reason,
                )
            )
            continue

        winner = ranked[0]
        ball_close = winner.min_ball_dist_norm <= max_ball_dist_norm
        ravel_strong = winner.ravel_touch_prob >= 0.45
        if not (ball_close or ravel_strong) or winner.score < min_winner_score:
            results.append(
                PrimaryActorAssignment(
                    event_id=evt.event_id,
                    action=evt.action,
                    start_ms=evt.start_ms,
                    end_ms=evt.end_ms,
                    status="unresolved",
                    selected_track_id=None,
                    identity_ref=None,
                    player_number=None,
                    confidence=0.0,
                    best_timestamp_ms=winner.best_timestamp_ms,
                    best_ball_xy=winner.best_ball_xy,
                    best_player_box=winner.best_player_box,
                    candidates=ranked[:4],
                    reason="ball_too_far_or_weak_contact_signal",
                )
            )
            continue

        total_top2 = winner.score + (ranked[1].score if len(ranked) > 1 else 0.0)
        share_conf = winner.score / total_top2 if total_top2 > 0 else 0.0
        required_ratio = min_winner_ratio
        depth_overlap = False
        if (
            len(ranked) > 1
            and winner.best_player_box is not None
            and ranked[1].best_player_box is not None
            and ranked[1].min_ball_dist_norm <= 0.45
            and abs(winner.best_timestamp_ms - ranked[1].best_timestamp_ms) <= 200
            and box_iou(winner.best_player_box, ranked[1].best_player_box) >= 0.12
        ):
            # End-line camera 2D depth overlap: two teammates stacked along the same ray
            required_ratio = max(required_ratio, 1.38)
            depth_overlap = True

        if len(ranked) > 1 and winner.score < required_ratio * ranked[1].score:
            results.append(
                PrimaryActorAssignment(
                    event_id=evt.event_id,
                    action=evt.action,
                    start_ms=evt.start_ms,
                    end_ms=evt.end_ms,
                    status="ambiguous",
                    selected_track_id=None,
                    identity_ref=None,
                    player_number=None,
                    confidence=share_conf,
                    best_timestamp_ms=winner.best_timestamp_ms,
                    best_ball_xy=winner.best_ball_xy,
                    best_player_box=winner.best_player_box,
                    candidates=ranked[:4],
                    reason=(
                        "depth_overlapping_teammates_near_ball"
                        if depth_overlap
                        else "multiple_players_equally_close_to_ball"
                    ),
                )
            )
            continue

        prox_quality = (
            math.exp(-winner.min_ball_dist_norm / 0.85)
            if winner.min_ball_dist_norm < 50.0
            else winner.ravel_touch_prob
        )
        conf = min(1.0, max(0.0, 0.55 * share_conf + 0.45 * prox_quality))
        results.append(
            PrimaryActorAssignment(
                event_id=evt.event_id,
                action=evt.action,
                start_ms=evt.start_ms,
                end_ms=evt.end_ms,
                status="confirmed",
                selected_track_id=winner.track_id,
                identity_ref=winner.identity_ref,
                player_number=winner.player_number,
                confidence=conf,
                best_timestamp_ms=winner.best_timestamp_ms,
                best_ball_xy=winner.best_ball_xy,
                best_player_box=winner.best_player_box,
                candidates=ranked[:4],
                reason="ball_pose_contact_match",
            )
        )
    return results


def apply_primary_actor_assignments(
    events: Sequence[ActionEvent],
    actor_assignments: Sequence[PrimaryActorAssignment],
    *,
    require_confirmed: bool = True,
) -> list[ActionEvent]:
    """Attach resolved primary-actor jersey numbers onto ``ActionEvent`` copies."""
    by_event = {item.event_id: item for item in actor_assignments}
    output: list[ActionEvent] = []
    for event in events:
        resolved = by_event.get(event.event_id)
        if resolved is None:
            output.append(event)
            continue
        if require_confirmed and resolved.status != "confirmed":
            output.append(event)
            continue
        if resolved.player_number is None:
            output.append(event)
            continue
        output.append(replace(event, player_number=resolved.player_number))
    return output
