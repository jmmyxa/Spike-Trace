"""Physics- and touch-corroborated volleyball contact discovery in canonical court space."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .ball_pose import BallPoseSegmentCache, fuse_ball_tracks
from .court import COURT_NET_Y_METERS, CourtCalibration

CONTACTS_FORMAT_VERSION = 1


@dataclass(frozen=True)
class BallContact:
    """Single detected ball-player contact event with court-plane coordinates and acting player box."""

    frame_index: int
    timestamp_seconds: float
    team_side: str
    score: float
    dv_px_per_sec: float
    ball_speed_px_per_sec: float
    ravel_touch_prob: float
    ball_player_dist_norm: float
    ball_xy: tuple[float, float]
    player_bbox_xyxy: tuple[float, float, float, float]
    player_court_xy: tuple[float, float]
    player_index: int
    ball_track_id: int
    rally_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_seconds": round(self.timestamp_seconds, 4),
            "team_side": self.team_side,
            "score": round(self.score, 4),
            "dv_px_per_sec": round(self.dv_px_per_sec, 2),
            "ball_speed_px_per_sec": round(self.ball_speed_px_per_sec, 2),
            "ravel_touch_prob": round(self.ravel_touch_prob, 4),
            "ball_player_dist_norm": round(self.ball_player_dist_norm, 4),
            "ball_xy": [round(self.ball_xy[0], 2), round(self.ball_xy[1], 2)],
            "player_bbox_xyxy": [round(v, 2) for v in self.player_bbox_xyxy],
            "player_court_xy": [round(self.player_court_xy[0], 3), round(self.player_court_xy[1], 3)],
            "player_index": self.player_index,
            "ball_track_id": self.ball_track_id,
            "rally_id": self.rally_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BallContact:
        bxy = data["ball_xy"]
        pbox = data["player_bbox_xyxy"]
        cxy = data["player_court_xy"]
        return cls(
            frame_index=int(data["frame_index"]),
            timestamp_seconds=float(data["timestamp_seconds"]),
            team_side=str(data["team_side"]),
            score=float(data["score"]),
            dv_px_per_sec=float(data["dv_px_per_sec"]),
            ball_speed_px_per_sec=float(data["ball_speed_px_per_sec"]),
            ravel_touch_prob=float(data["ravel_touch_prob"]),
            ball_player_dist_norm=float(data["ball_player_dist_norm"]),
            ball_xy=(float(bxy[0]), float(bxy[1])),
            player_bbox_xyxy=(float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3])),
            player_court_xy=(float(cxy[0]), float(cxy[1])),
            player_index=int(data["player_index"]),
            ball_track_id=int(data["ball_track_id"]),
            rally_id=str(data["rally_id"]) if data.get("rally_id") is not None else None,
        )


@dataclass(frozen=True)
class ContactDiscoveryConfig:
    """Thresholds for smooth-track physics + 9m x 18m court + RAVEL Touch contact discovery."""

    dv_threshold_px_per_sec: float = 450.0
    min_ball_speed_px_per_sec: float = 250.0
    max_player_dist_norm: float = 0.95
    gravity_norm_per_sec2: float = 0.50
    velocity_window_frames: int = 5
    nms_window_seconds: float = 0.50
    require_live_flight_track: bool = True
    min_live_track_duration_seconds: float = 0.60
    min_live_track_path_norm: float = 0.25
    high_air_y_norm: float = 0.36
    min_high_air_frames: int = 3
    use_ravel_touch: bool = True
    ravel_touch_threshold_near: float = 0.45
    ravel_touch_threshold_far: float = 0.08
    court_x_margin_m: float = 1.2
    court_y_margin_m: float = 2.5
    min_pose_confidence: float = 0.28
    min_track_points: int = 6


def fit_ball_velocity(
    xy_norm: np.ndarray,
    track_id: np.ndarray,
    frame_index: int,
    direction: int,
    *,
    fps: float = 30.0,
    window_frames: int = 5,
    min_points: int = 3,
) -> np.ndarray | None:
    """Fit linear ball velocity ``(vx, vy)`` in normalized frame units/sec along one smooth track."""
    t0 = int(track_id[frame_index])
    if t0 < 0:
        return None
    n = len(xy_norm)
    pts_t: list[float] = []
    pts_xy: list[np.ndarray] = []
    for step in range(window_frames + 1):
        j = frame_index + direction * step
        if 0 <= j < n and int(track_id[j]) == t0 and not np.isnan(xy_norm[j, 0]):
            pts_t.append((j - frame_index) / fps)
            pts_xy.append(xy_norm[j])
    if len(pts_t) < min_points:
        return None
    t_arr = np.asarray(pts_t, dtype=np.float64)
    p_arr = np.asarray(pts_xy, dtype=np.float64)
    t_mean = float(t_arr.mean())
    denom = float(np.sum((t_arr - t_mean) ** 2))
    if denom < 1e-8:
        return None
    vx = float(np.sum((t_arr - t_mean) * (p_arr[:, 0] - p_arr[:, 0].mean())) / denom)
    vy = float(np.sum((t_arr - t_mean) * (p_arr[:, 1] - p_arr[:, 1].mean())) / denom)
    return np.array([vx, vy], dtype=np.float64)


def _select_live_flight_tracks(
    xy_norm: np.ndarray,
    track_id: np.ndarray,
    *,
    fps: float,
    cfg: ContactDiscoveryConfig,
) -> set[int]:
    live_ids: set[int] = set()
    unique_ids = sorted({int(val) for val in track_id.tolist() if val >= 0})
    for tid in unique_ids:
        if not cfg.require_live_flight_track:
            live_ids.add(tid)
            continue
        idxs = np.where(track_id == tid)[0]
        if len(idxs) < 2:
            continue
        duration_s = float(idxs[-1] - idxs[0]) / max(fps, 1.0)
        pts = xy_norm[idxs]
        path_len = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
        high_air = int(np.sum(pts[:, 1] < cfg.high_air_y_norm))
        if (
            duration_s >= cfg.min_live_track_duration_seconds
            and path_len >= cfg.min_live_track_path_norm
        ) or high_air >= cfg.min_high_air_frames:
            live_ids.add(tid)
    return live_ids


def _player_ball_distance_norm(
    bx_px: float,
    by_px: float,
    box_xyxy: np.ndarray,
    kpts: np.ndarray,
) -> float:
    x1, y1, x2, y2 = float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3])
    ph = max(y2 - y1, 35.0)
    cand_pts: list[tuple[float, float]] = [(0.5 * (x1 + x2), y1 + 0.35 * ph)]
    for kid in (0, 5, 6, 7, 8, 9, 10):
        if float(kpts[kid, 2]) >= 0.25:
            cand_pts.append((float(kpts[kid, 0]), float(kpts[kid, 1])))
    raw_d = min(float(np.hypot(bx_px - px, by_px - py)) for px, py in cand_pts)
    box_d = float(np.hypot(max(x1 - bx_px, 0.0, bx_px - x2), max(y1 - by_px, 0.0, by_px - y2)))
    return min(raw_d, box_d) / ph


def discover_contacts(
    cache: BallPoseSegmentCache,
    calibration: CourtCalibration,
    *,
    target_side: str | None = None,
    config: ContactDiscoveryConfig | None = None,
    rally_id: str | None = None,
) -> list[BallContact]:
    """Discover ball-player contacts using fused smooth ball tracks, gravity-subtracted impulse,
    canonical 9m x 18m court filtering, and optional RAVEL-VB-013 Touch corroboration.
    """
    if target_side is not None and target_side not in ("near", "far"):
        raise ValueError(f"target_side must be 'near', 'far', or None; got {target_side!r}")
    cfg = config or ContactDiscoveryConfig()
    n = cache.num_frames
    if n < 2 * cfg.velocity_window_frames + 1:
        return []

    w_f = float(cache.video_width)
    h_f = float(cache.video_height)
    xy_norm, track_id = fuse_ball_tracks(
        video_width=cache.video_width,
        video_height=cache.video_height,
        ball_v4c=cache.ball_v4c if np.any(cache.ball_v4c[:, 2] > 0) else None,
        ball_grid=cache.ball_grid if np.any(cache.ball_grid[:, 2] > 0) else None,
        ball_ravel=cache.ball_ravel if np.any(cache.ball_ravel[:, 2] > 0) else None,
        min_track_points=cfg.min_track_points,
    )
    live_tids = _select_live_flight_tracks(xy_norm, track_id, fps=cache.eff_fps, cfg=cfg)
    has_ravel = cfg.use_ravel_touch and bool(np.any(cache.ravel_players[:, :, 5] > 0.0))

    scores = np.zeros(n, dtype=np.float32)
    candidates: list[BallContact | None] = [None] * n
    dt_mid = cfg.velocity_window_frames / max(cache.eff_fps, 1.0)
    gravity_vec = np.array([0.0, cfg.gravity_norm_per_sec2 * dt_mid], dtype=np.float64)

    for idx in range(cfg.velocity_window_frames, n - cfg.velocity_window_frames):
        tid = int(track_id[idx])
        if tid not in live_tids:
            continue
        v_pre = fit_ball_velocity(
            xy_norm, track_id, idx, -1, fps=cache.eff_fps, window_frames=cfg.velocity_window_frames
        )
        v_post = fit_ball_velocity(
            xy_norm, track_id, idx, +1, fps=cache.eff_fps, window_frames=cfg.velocity_window_frames
        )
        if v_pre is None or v_post is None:
            continue

        dv_px = float(np.linalg.norm((v_post - v_pre) - gravity_vec)) * h_f
        spd_pre = float(np.linalg.norm(v_pre))
        spd_post = float(np.linalg.norm(v_post))
        spd_px = max(spd_pre, spd_post) * h_f
        if dv_px < cfg.dv_threshold_px_per_sec or spd_px < cfg.min_ball_speed_px_per_sec:
            continue

        cos_sim = float(np.dot(v_pre, v_post) / (spd_pre * spd_post + 1e-6))
        spd_ratio = float(spd_post / (spd_pre + 0.05))
        if cos_sim > 0.85 and 0.65 < spd_ratio < 1.55:
            continue

        bx_px = float(xy_norm[idx, 0]) * w_f
        by_px = float(xy_norm[idx, 1]) * h_f
        pfi = min(idx // max(cache.pose_stride, 1), len(cache.pose_boxes) - 1)

        best_all_dn = 999.0
        best_all_side = ""
        best_match: tuple[float, int, str, tuple[float, float, float, float], tuple[float, float]] | None = None

        for m in range(cache.pose_boxes.shape[1]):
            if float(cache.pose_boxes[pfi, m, 4]) < cfg.min_pose_confidence:
                continue
            box = cache.pose_boxes[pfi, m, :4]
            fx = 0.5 * (float(box[0]) + float(box[2]))
            fy = float(box[3])
            try:
                cx_m, cy_m = calibration.image_to_court(fx, fy)
            except ValueError:
                continue
            if not calibration.is_in_playable_zone(
                cx_m, cy_m, x_margin_m=cfg.court_x_margin_m, y_margin_m=cfg.court_y_margin_m
            ):
                continue
            p_side = calibration.classify_side(cy_m, net_y_meters=COURT_NET_Y_METERS)
            dn = _player_ball_distance_norm(bx_px, by_px, box, cache.pose_kpts[pfi, m])
            if dn < best_all_dn:
                best_all_dn = dn
                best_all_side = p_side
            if (target_side is None or p_side == target_side) and (
                best_match is None or dn < best_match[0]
            ):
                    best_match = (
                        dn,
                        m,
                        p_side,
                        (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        (cx_m, cy_m),
                    )

        if best_match is None or best_match[0] > cfg.max_player_dist_norm:
            continue
        best_dn, best_m, chosen_side, chosen_box, chosen_court_xy = best_match
        if target_side is not None and best_all_side != target_side and best_dn > best_all_dn + 0.20:
            continue

        best_side_tp = 0.0
        best_opp_tp = 0.0
        if has_ravel:
            for j in range(max(0, idx - 4), min(n, idx + 5)):
                for q in range(cache.ravel_players.shape[1]):
                    if float(cache.ravel_players[j, q, 4]) < 0.30:
                        continue
                    rx1, ry1, rx2, ry2 = (float(cache.ravel_players[j, q, k]) for k in range(4))
                    rph = max(ry2 - ry1, 35.0)
                    try:
                        rcx, rcy = calibration.image_to_court(0.5 * (rx1 + rx2), ry2)
                    except ValueError:
                        continue
                    if not calibration.is_in_playable_zone(
                        rcx, rcy, x_margin_m=cfg.court_x_margin_m, y_margin_m=cfg.court_y_margin_m
                    ):
                        continue
                    rdn = float(np.hypot(max(rx1 - bx_px, 0.0, bx_px - rx2), max(ry1 - by_px, 0.0, by_px - ry2)) / rph)
                    if rdn > 1.3:
                        continue
                    r_side = calibration.classify_side(rcy, net_y_meters=COURT_NET_Y_METERS)
                    tp = float(cache.ravel_players[j, q, 5])
                    if r_side == chosen_side:
                        best_side_tp = max(best_side_tp, tp)
                    else:
                        best_opp_tp = max(best_opp_tp, tp)

            tp_req = cfg.ravel_touch_threshold_near if chosen_side == "near" else cfg.ravel_touch_threshold_far
            if best_side_tp < tp_req:
                continue
            if best_opp_tp > best_side_tp + 0.30 and best_side_tp < 0.55:
                continue

        score = (dv_px / 600.0) * (0.4 + best_side_tp if has_ravel else 1.0) / (0.5 + best_dn)
        scores[idx] = float(score)
        candidates[idx] = BallContact(
            frame_index=idx,
            timestamp_seconds=float(cache.timestamps[idx]),
            team_side=chosen_side,
            score=float(score),
            dv_px_per_sec=dv_px,
            ball_speed_px_per_sec=spd_px,
            ravel_touch_prob=best_side_tp,
            ball_player_dist_norm=best_dn,
            ball_xy=(bx_px, by_px),
            player_bbox_xyxy=chosen_box,
            player_court_xy=chosen_court_xy,
            player_index=best_m,
            ball_track_id=tid,
            rally_id=rally_id,
        )

    nms_win = max(1, round(cfg.nms_window_seconds * cache.eff_fps))
    used = np.zeros(n, dtype=bool)
    selected: list[BallContact] = []
    for idx in np.argsort(-scores):
        if scores[idx] <= 0.0:
            break
        if used[idx]:
            continue
        used[max(0, int(idx) - nms_win) : min(n, int(idx) + nms_win + 1)] = True
        contact = candidates[int(idx)]
        if contact is not None:
            selected.append(contact)

    selected.sort(key=lambda item: item.timestamp_seconds)
    return selected


def write_contacts_json(
    contacts: Sequence[BallContact],
    output_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist detected contacts to a UTF-8 JSON file."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CONTACTS_FORMAT_VERSION,
        "contact_count": len(contacts),
        "contacts": [item.to_dict() for item in contacts],
    }
    if metadata:
        payload["metadata"] = metadata
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dst


def load_contacts_json(path: str | Path) -> list[BallContact]:
    """Load a list of ``BallContact`` records from a JSON file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("contacts"), list):
        raise TypeError("Contacts JSON must contain a 'contacts' list")
    return [BallContact.from_dict(item) for item in payload["contacts"]]
