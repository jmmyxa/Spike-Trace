"""Pose-guided player tracking, torso extraction, and chroma track-purity splitting."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# COCO-17 keypoint indices used by YOLO pose models
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_HIP = 11
KP_R_HIP = 12

FIXED_CAM_BOTSORT_YAML = """tracker_type: botsort
track_high_thresh: 0.35
track_low_thresh: 0.15
new_track_thresh: 0.35
track_buffer: 15
match_thresh: 0.75
fuse_score: True
gmc_method: None
proximity_thresh: 0.5
appearance_thresh: 0.75
with_reid: True
model: auto
"""


@dataclass(frozen=True, slots=True)
class TorsoExtraction:
    """Result of pose-guided torso ROI localization on a single frame."""

    box_xyxy: tuple[int, int, int, int] | None
    keypoint_confidence: float
    view_hint: str  # back | front | side | occluded | not_visible
    shoulder_width_ratio: float


@dataclass(frozen=True, slots=True)
class HsvRange:
    """Inclusive OpenCV HSV range (H in 0..179, S/V in 0..255).

    If ``h_min > h_max``, hue wraps around 0/179 (useful for red/maroon jerseys).
    """

    h_min: float
    h_max: float
    s_min: float = 0.0
    s_max: float = 255.0
    v_min: float = 0.0
    v_max: float = 255.0

    def matches(self, hsv: tuple[float, float, float]) -> bool:
        h, s, v = hsv
        if not (self.s_min <= s <= self.s_max and self.v_min <= v <= self.v_max):
            return False
        if self.h_min <= self.h_max:
            return self.h_min <= h <= self.h_max
        return h >= self.h_min or h <= self.h_max


@dataclass(frozen=True, slots=True)
class TeamColorProfile:
    """Configurable appearance profile supporting main jersey, libero, and exclusions."""

    main_jerseys: tuple[HsvRange, ...] = ()
    libero_jerseys: tuple[HsvRange, ...] = ()
    opponent_jerseys: tuple[HsvRange, ...] = ()
    out_of_scope_jerseys: tuple[HsvRange, ...] = ()


@dataclass(slots=True)
class TrackedFrameObservation:
    """One pose-tracked player observation with optional torso/body image crops."""

    frame_index: int
    timestamp_ms: int
    box_xyxy: tuple[float, float, float, float]
    det_confidence: float
    court_side: str = "unknown"
    torso_xyxy: tuple[int, int, int, int] | None = None
    torso_width: int = 0
    torso_height: int = 0
    keypoint_confidence: float = 0.0
    sharpness: float = 0.0
    view_hint: str = "not_visible"
    ocr_quality_score: float = 0.0
    torso_chroma_ab: tuple[float, float] | None = None
    torso_hsv: tuple[float, float, float] | None = None
    body_crop_bgr: np.ndarray | None = None
    torso_crop_bgr: np.ndarray | None = None


@dataclass(slots=True)
class PureTrackSegment:
    """Short-lived, purity-checked player track segment from a single pipeline run."""

    track_id: str
    raw_track_id: int
    split_index: int
    court_side: str
    observations: list[TrackedFrameObservation] = field(default_factory=list)
    jersey_hsv_median: tuple[float, float, float] | None = None
    team: str = "unknown"
    team_confidence: float = 0.0

    @property
    def start_ms(self) -> int:
        return self.observations[0].timestamp_ms

    @property
    def end_ms(self) -> int:
        return self.observations[-1].timestamp_ms

    @property
    def frame_count(self) -> int:
        return len(self.observations)


def extract_torso_roi(
    frame_shape: tuple[int, int],
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    *,
    min_kp_conf: float = 0.25,
    min_mean_kp_conf: float = 0.40,
    side_ratio_threshold: float = 0.28,
    face_front_threshold: float = 0.45,
) -> TorsoExtraction:
    """Derive a tight torso crop and coarse orientation from COCO-17 keypoints."""
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    torso_ids = (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP)
    confs = [float(keypoints_conf[idx]) for idx in torso_ids]
    mean_conf = float(np.mean(confs))
    if min(confs) < min_kp_conf or mean_conf < min_mean_kp_conf:
        return TorsoExtraction(None, mean_conf, "occluded", 0.0)

    pts = np.asarray(keypoints_xy, dtype=np.float64)[list(torso_ids)]
    x1, x2 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y1, y2 = float(pts[:, 1].min()), float(pts[:, 1].max())
    raw_w = x2 - x1
    raw_h = y2 - y1
    if raw_h < 10.0 or raw_w < 6.0:
        return TorsoExtraction(None, mean_conf, "not_visible", 0.0)

    shoulder_w = abs(float(keypoints_xy[KP_L_SHOULDER][0] - keypoints_xy[KP_R_SHOULDER][0]))
    ratio = shoulder_w / max(raw_h, 1.0)
    face_conf = float(
        np.mean(
            [
                float(keypoints_conf[KP_NOSE]),
                float(keypoints_conf[KP_L_EYE]),
                float(keypoints_conf[KP_R_EYE]),
            ]
        )
    )
    if ratio < side_ratio_threshold:
        view_hint = "side"
    elif face_conf >= face_front_threshold:
        view_hint = "front"
    else:
        view_hint = "back"

    pad_x = max(5.0, raw_w * 0.22)
    pad_y = max(4.0, raw_h * 0.14)
    ix1 = max(0, math.floor(x1 - pad_x))
    iy1 = max(0, math.floor(y1 - pad_y))
    ix2 = min(frame_w, math.ceil(x2 + pad_x))
    iy2 = min(frame_h, math.ceil(y2 + pad_y))
    if ix2 - ix1 < 8 or iy2 - iy1 < 8:
        return TorsoExtraction(None, mean_conf, "not_visible", ratio)

    return TorsoExtraction((ix1, iy1, ix2, iy2), mean_conf, view_hint, ratio)


def compute_laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    """Measure edge sharpness on a BGR crop using variance of Laplacian."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
        return 0.0
    import cv2

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_torso_chroma_ab(
    torso_bgr: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float, float]] | None:
    """Return lighting-invariant CIE-LAB chroma ``(a*, b*)`` and median HSV.

    Dropping the ``L*`` luminance channel prevents lighting/shadow changes from
    over-splitting a continuous player track while still catching jersey color
    swaps (e.g. libero blue -> maroon, or red -> navy).
    """
    if torso_bgr.size == 0 or min(torso_bgr.shape[:2]) < 8:
        return None
    import cv2

    h, w = torso_bgr.shape[:2]
    inner = torso_bgr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    if inner.size == 0:
        inner = torso_bgr
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab_med = np.median(lab, axis=0)
    hsv_med = np.median(hsv, axis=0)
    return (
        (float(lab_med[1]), float(lab_med[2])),
        (float(hsv_med[0]), float(hsv_med[1]), float(hsv_med[2])),
    )


def classify_jersey_team(
    hsv_median: tuple[float, float, float] | None,
    profile: TeamColorProfile | None,
) -> tuple[str, float]:
    """Classify track team using an explicit jersey color profile (never guesses)."""
    if hsv_median is None or profile is None:
        return "unknown", 0.0
    for rng in profile.out_of_scope_jerseys:
        if rng.matches(hsv_median):
            return "out_of_scope", 0.85
    for rng in profile.main_jerseys:
        if rng.matches(hsv_median):
            return "target", 0.85
    for rng in profile.libero_jerseys:
        if rng.matches(hsv_median):
            return "target", 0.80
    for rng in profile.opponent_jerseys:
        if rng.matches(hsv_median):
            return "opponent", 0.80
    return "unknown", 0.0


def split_track_by_purity(
    observations: Sequence[TrackedFrameObservation],
    *,
    max_gap_ms: int = 650,
    chroma_jump_threshold: float = 26.0,
    min_frames: int = 6,
) -> tuple[list[list[TrackedFrameObservation]], int]:
    """Split a raw tracker trajectory on occlusion gaps or jersey chroma jumps.

    Requires two consecutive chroma-jump frames before splitting so single-frame
    arm/ball occlusions do not needlessly fragment a healthy track.
    """
    if not observations:
        return [], 0
    if max_gap_ms < 0 or chroma_jump_threshold <= 0 or min_frames <= 0:
        raise ValueError("max_gap_ms >= 0, chroma_jump_threshold > 0, and min_frames > 0 required.")

    ordered = sorted(observations, key=lambda item: item.timestamp_ms)
    segments: list[list[TrackedFrameObservation]] = [[]]
    ema_ab: np.ndarray | None = None
    consecutive_jumps = 0
    splits = 0

    for obs in ordered:
        cur_seg = segments[-1]
        if cur_seg:
            gap_ms = obs.timestamp_ms - cur_seg[-1].timestamp_ms
            if gap_ms > max_gap_ms:
                segments.append([obs])
                ema_ab = (
                    np.array(obs.torso_chroma_ab, dtype=np.float64)
                    if obs.torso_chroma_ab is not None
                    else None
                )
                consecutive_jumps = 0
                splits += 1
                continue

        if obs.torso_chroma_ab is not None and obs.keypoint_confidence >= 0.50 and obs.torso_height >= 20:
            cur_ab = np.array(obs.torso_chroma_ab, dtype=np.float64)
            if ema_ab is None:
                ema_ab = cur_ab
                consecutive_jumps = 0
            else:
                dist = float(np.linalg.norm(cur_ab - ema_ab))
                if dist >= chroma_jump_threshold:
                    consecutive_jumps += 1
                    if consecutive_jumps >= 2:
                        prev_obs = cur_seg.pop() if cur_seg else None
                        new_seg = [prev_obs, obs] if prev_obs is not None else [obs]
                        segments.append(new_seg)
                        ema_ab = cur_ab
                        consecutive_jumps = 0
                        splits += 1
                        continue
                else:
                    consecutive_jumps = 0
                    ema_ab = 0.80 * ema_ab + 0.20 * cur_ab

        cur_seg.append(obs)

    valid_segments = [seg for seg in segments if len(seg) >= min_frames]
    return valid_segments, splits


def select_top_ocr_frames(
    observations: Sequence[TrackedFrameObservation],
    *,
    max_frames: int = 8,
    min_frame_gap: int = 4,
    min_torso_height: int = 24,
) -> list[TrackedFrameObservation]:
    """Select diverse, sharp, non-side torso observations for OCR."""
    if max_frames <= 0:
        return []
    candidates = [
        obs
        for obs in observations
        if obs.torso_crop_bgr is not None
        and obs.torso_height >= min_torso_height
        and obs.view_hint in {"back", "front"}
    ]
    if not candidates:
        candidates = [
            obs
            for obs in observations
            if obs.torso_crop_bgr is not None and obs.torso_height >= max(16, min_torso_height - 4)
        ]
    candidates.sort(key=lambda obs: obs.ocr_quality_score, reverse=True)

    chosen: list[TrackedFrameObservation] = []
    for cand in candidates:
        if all(abs(cand.frame_index - prev.frame_index) >= min_frame_gap for prev in chosen):
            chosen.append(cand)
            if len(chosen) >= max_frames:
                break
    if len(chosen) < min(3, len(candidates)):
        for cand in candidates:
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) >= min(max_frames, len(candidates)):
                    break
    return chosen


class YoloPoseTracker:
    """Lazy-loading YOLO pose detector + fixed-camera BoT-SORT tracker."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str = "cuda",
        imgsz: int = 1280,
        conf: float = 0.35,
        iou: float = 0.50,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self._model: Any = None
        self._tracker_cfg_path: Path | None = None

    @property
    def model_version(self) -> str:
        return f"yolo-pose:{self.weights_path.name}+botsort-fixed-reid"

    def _ensure_loaded(self) -> tuple[Any, Path]:
        if self._model is None:
            from ultralytics import YOLO

            if not self.weights_path.is_file():
                raise FileNotFoundError(f"Pose weights not found: {self.weights_path}")
            self._model = YOLO(str(self.weights_path))
        if self._tracker_cfg_path is None or not self._tracker_cfg_path.is_file():
            tmp_dir = Path(tempfile.gettempdir()) / "spiketrace_identity"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = tmp_dir / "botsort_fixed_cam.yaml"
            cfg_path.write_text(FIXED_CAM_BOTSORT_YAML, encoding="utf-8")
            self._tracker_cfg_path = cfg_path
        return self._model, self._tracker_cfg_path

    def track_video_segment(
        self,
        video_path: str | Path,
        start_seconds: float,
        end_seconds: float,
        *,
        court_side: str = "unknown",
        court_roi: tuple[int, int, int, int] | None = None,
        min_box_height: int = 48,
        frame_step: int = 2,
        team_profile: TeamColorProfile | None = None,
        max_gap_ms: int = 650,
        chroma_jump_threshold: float = 26.0,
        min_track_frames: int = 6,
        track_id_prefix: str = "trk",
    ) -> tuple[list[PureTrackSegment], dict[str, int]]:
        """Track players across ``[start_seconds, end_seconds]`` and return pure segments."""
        import cv2

        model, tracker_cfg = self._ensure_loaded()
        path = Path(video_path).expanduser().resolve()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0:
                raise RuntimeError(f"Invalid FPS ({fps}) for video: {path}")
            start_frame = max(0, round(start_seconds * fps))
            end_frame = max(start_frame, round(end_seconds * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            # Reset Ultralytics tracker state between independent segments
            if hasattr(model, "predictor") and model.predictor is not None:
                model.predictor = None

            raw_tracks: dict[int, list[TrackedFrameObservation]] = {}
            cur_frame = start_frame
            while cur_frame <= end_frame:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if (cur_frame - start_frame) % max(1, frame_step) != 0:
                    cur_frame += 1
                    continue

                frame_h, frame_w = frame.shape[:2]
                results = model.track(
                    frame,
                    persist=True,
                    tracker=str(tracker_cfg),
                    conf=self.conf,
                    iou=self.iou,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
                res = results[0]
                if res.boxes is None or res.boxes.id is None or res.keypoints is None:
                    cur_frame += 1
                    continue

                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                boxes_conf = res.boxes.conf.cpu().numpy()
                track_ids = res.boxes.id.int().cpu().numpy()
                kps_xy_all = res.keypoints.xy.cpu().numpy()
                kps_conf_all = res.keypoints.conf.cpu().numpy()

                timestamp_ms = round((cur_frame / fps) * 1000.0)
                for box, conf, raw_tid, kxy, kcf in zip(
                    boxes_xyxy, boxes_conf, track_ids, kps_xy_all, kps_conf_all
                ):
                    bx1, by1, bx2, by2 = (float(v) for v in box)
                    bh, bw = by2 - by1, bx2 - bx1
                    if bh < min_box_height or bw < 14.0:
                        continue

                    if court_roi is not None:
                        rx1, ry1, rx2, ry2 = court_roi
                        foot_x = 0.5 * (bx1 + bx2)
                        foot_y = by1 + 0.88 * bh
                        if not (rx1 <= foot_x <= rx2 and ry1 <= foot_y <= ry2):
                            continue

                    mx, my = bw * 0.08, bh * 0.05
                    cx1 = max(0, math.floor(bx1 - mx))
                    cy1 = max(0, math.floor(by1 - my))
                    cx2 = min(frame_w, math.ceil(bx2 + mx))
                    cy2 = min(frame_h, math.ceil(by2 + my))
                    body_crop = frame[cy1:cy2, cx1:cx2].copy()
                    if body_crop.size == 0:
                        continue

                    torso_info = extract_torso_roi((frame_h, frame_w), kxy, kcf)
                    if torso_info.box_xyxy is not None:
                        tx1, ty1, tx2, ty2 = torso_info.box_xyxy
                        torso_crop = frame[ty1:ty2, tx1:tx2].copy()
                        tw, th = tx2 - tx1, ty2 - ty1
                        sharp = compute_laplacian_sharpness(torso_crop)
                        view_mult = {
                            "back": 1.25,
                            "front": 1.0,
                            "side": 0.20,
                        }.get(torso_info.view_hint, 0.1)
                        ocr_score = th * torso_info.keypoint_confidence * min(sharp / 120.0, 2.5) * view_mult
                        color_pair = compute_torso_chroma_ab(torso_crop)
                        chroma_ab = color_pair[0] if color_pair is not None else None
                        hsv_med = color_pair[1] if color_pair is not None else None
                    else:
                        torso_crop = None
                        tw, th = 0, 0
                        sharp = 0.0
                        ocr_score = 0.0
                        chroma_ab = None
                        hsv_med = None

                    raw_tracks.setdefault(int(raw_tid), []).append(
                        TrackedFrameObservation(
                            frame_index=cur_frame,
                            timestamp_ms=timestamp_ms,
                            box_xyxy=(bx1, by1, bx2, by2),
                            det_confidence=float(conf),
                            court_side=court_side,
                            torso_xyxy=torso_info.box_xyxy,
                            torso_width=tw,
                            torso_height=th,
                            keypoint_confidence=torso_info.keypoint_confidence,
                            sharpness=sharp,
                            view_hint=torso_info.view_hint,
                            ocr_quality_score=ocr_score,
                            torso_chroma_ab=chroma_ab,
                            torso_hsv=hsv_med,
                            body_crop_bgr=body_crop,
                            torso_crop_bgr=torso_crop,
                        )
                    )
                cur_frame += 1
        finally:
            cap.release()

        pure_segments: list[PureTrackSegment] = []
        total_splits = 0
        for raw_tid in sorted(raw_tracks):
            segs, splits = split_track_by_purity(
                raw_tracks[raw_tid],
                max_gap_ms=max_gap_ms,
                chroma_jump_threshold=chroma_jump_threshold,
                min_frames=min_track_frames,
            )
            total_splits += splits
            for idx, seg in enumerate(segs):
                suffix = "" if len(segs) == 1 else f"_{idx:02d}"
                hsvs = [obs.torso_hsv for obs in seg if obs.torso_hsv is not None]
                hsv_med = None
                if hsvs:
                    arr = np.asarray(hsvs, dtype=np.float64)
                    hsv_med = (
                        float(np.median(arr[:, 0])),
                        float(np.median(arr[:, 1])),
                        float(np.median(arr[:, 2])),
                    )
                team, team_conf = classify_jersey_team(hsv_med, team_profile)
                pure_segments.append(
                    PureTrackSegment(
                        track_id=f"{track_id_prefix}_{raw_tid:04d}{suffix}",
                        raw_track_id=raw_tid,
                        split_index=idx,
                        court_side=court_side,
                        observations=seg,
                        jersey_hsv_median=hsv_med,
                        team=team,
                        team_confidence=team_conf,
                    )
                )

        pure_segments.sort(key=lambda item: (item.start_ms, item.track_id))
        return pure_segments, {
            "raw_tracks": len(raw_tracks),
            "splits_triggered": total_splits,
            "pure_tracks": len(pure_segments),
        }
