"""Canonical 9m x 18m volleyball court calibration and homography projection."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

COURT_WIDTH_METERS = 9.0
COURT_LENGTH_METERS = 18.0
COURT_NET_Y_METERS = 9.0
COURT_ATTACK_LINE_OFFSET_METERS = 3.0
COURT_CALIBRATION_FORMAT_VERSION = 1

DEFAULT_WORLD_CORNERS_METERS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (COURT_WIDTH_METERS, 0.0),
    (0.0, COURT_LENGTH_METERS),
    (COURT_WIDTH_METERS, COURT_LENGTH_METERS),
)


@dataclass(frozen=True)
class CourtCalibration:
    """Homography mapping between video pixels and canonical 9m x 18m court meters.

    Canonical coordinate system:
    - ``x`` in ``[0, 9]`` meters (left sideline to right sideline from camera view)
    - ``y`` in ``[0, 18]`` meters (``y = 0`` far baseline, ``y = 9`` net centerline,
      ``y = 18`` near baseline)
    """

    match_id: str
    video_width: int
    video_height: int
    world_points: tuple[tuple[float, float], ...]
    image_points: tuple[tuple[float, float], ...]
    h_world_to_image: tuple[tuple[float, float, float], ...]
    h_image_to_world: tuple[tuple[float, float, float], ...]

    def world_to_image_matrix(self) -> np.ndarray:
        return np.asarray(self.h_world_to_image, dtype=np.float64)

    def image_to_world_matrix(self) -> np.ndarray:
        return np.asarray(self.h_image_to_world, dtype=np.float64)

    def image_to_court(self, x_px: float, y_px: float) -> tuple[float, float]:
        return project_point(self.image_to_world_matrix(), x_px, y_px)

    def court_to_image(self, x_m: float, y_m: float) -> tuple[float, float]:
        return project_point(self.world_to_image_matrix(), x_m, y_m)

    @staticmethod
    def classify_side(y_m: float, *, net_y_meters: float = COURT_NET_Y_METERS) -> str:
        """Return ``'near'`` for ``y_m >= net_y`` and ``'far'`` otherwise."""
        return "near" if y_m >= net_y_meters else "far"

    @staticmethod
    def distance_from_net(y_m: float, *, net_y_meters: float = COURT_NET_Y_METERS) -> float:
        """Unsigned distance in meters from the net centerline."""
        return abs(float(y_m) - net_y_meters)

    @staticmethod
    def is_in_playable_zone(
        x_m: float,
        y_m: float,
        *,
        x_margin_m: float = 1.2,
        y_margin_m: float = 2.5,
    ) -> bool:
        """Check whether a court-plane ground point is within the playable court + service zone."""
        return (
            -x_margin_m <= x_m <= COURT_WIDTH_METERS + x_margin_m
            and -y_margin_m <= y_m <= COURT_LENGTH_METERS + y_margin_m
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": COURT_CALIBRATION_FORMAT_VERSION,
            "match_id": self.match_id,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "world_points": [list(pt) for pt in self.world_points],
            "image_points": [list(pt) for pt in self.image_points],
            "h_world_to_image": [list(row) for row in self.h_world_to_image],
            "h_image_to_world": [list(row) for row in self.h_image_to_world],
        }


def _normalize_points_2d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    shifted = points - mean
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    if mean_dist < 1e-9 or not math.isfinite(mean_dist):
        raise ValueError("Calibration points are degenerate (zero spread)")
    scale = math.sqrt(2.0) / mean_dist
    t_mat = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hom = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    norm = (t_mat @ hom.T).T
    return norm[:, :2], t_mat


def compute_homography(
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute a 3x3 planar homography mapping ``src_points`` -> ``dst_points`` via normalized DLT."""
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("src_points and dst_points must both have shape (N, 2)")
    if len(src) < 4:
        raise ValueError("At least 4 point correspondences are required for homography")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Calibration points must be finite numbers")

    src_n, t_src = _normalize_points_2d(src)
    dst_n, t_dst = _normalize_points_2d(dst)

    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    a_mat = np.asarray(rows, dtype=np.float64)
    _, singular_vals, vt = np.linalg.svd(a_mat)
    if singular_vals[-2] < 1e-10:
        raise ValueError("Calibration points are collinear or degenerate")

    h_norm = vt[-1].reshape(3, 3)
    h_mat = np.linalg.inv(t_dst) @ h_norm @ t_src
    if abs(float(h_mat[2, 2])) < 1e-12:
        norm = float(np.linalg.norm(h_mat))
        if norm < 1e-12:
            raise ValueError("Computed homography matrix is singular")
        h_mat = h_mat / norm
    else:
        h_mat = h_mat / h_mat[2, 2]

    if abs(float(np.linalg.det(h_mat))) < 1e-12:
        raise ValueError("Computed homography matrix is singular")
    return h_mat


def project_point(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Project a single 2D point through a 3x3 homography matrix."""
    p = homography @ np.array([float(x), float(y), 1.0], dtype=np.float64)
    denom = float(p[2])
    if abs(denom) < 1e-8:
        raise ValueError("Point projects to infinity under homography")
    return float(p[0] / denom), float(p[1] / denom)


def _matrix_to_tuple(mat: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (float(mat[r, 0]), float(mat[r, 1]), float(mat[r, 2])) for r in range(3)
    )


def calibrate_court(
    world_points: Sequence[Sequence[float]],
    image_points: Sequence[Sequence[float]],
    *,
    match_id: str,
    video_width: int,
    video_height: int,
) -> CourtCalibration:
    """Create a validated ``CourtCalibration`` from 4+ world/image point correspondences."""
    if video_width <= 0 or video_height <= 0:
        raise ValueError("video_width and video_height must be positive")
    if not match_id.strip():
        raise ValueError("match_id must be non-empty")

    h_w2i = compute_homography(world_points, image_points)
    h_i2w = np.linalg.inv(h_w2i)
    if abs(float(h_i2w[2, 2])) > 1e-12:
        h_i2w = h_i2w / h_i2w[2, 2]

    w_tuple = tuple((float(p[0]), float(p[1])) for p in world_points)
    i_tuple = tuple((float(p[0]), float(p[1])) for p in image_points)
    return CourtCalibration(
        match_id=match_id.strip(),
        video_width=int(video_width),
        video_height=int(video_height),
        world_points=w_tuple,
        image_points=i_tuple,
        h_world_to_image=_matrix_to_tuple(h_w2i),
        h_image_to_world=_matrix_to_tuple(h_i2w),
    )


def parse_point_pairs(spec: str) -> list[tuple[float, float]]:
    """Parse semicolon-separated 2D points such as ``'526,487;1060,471;296,652;1435,612'``."""
    parts = [part.strip() for part in spec.split(";") if part.strip()]
    if len(parts) < 4:
        raise ValueError("Point specification must contain at least 4 'x,y' pairs separated by ';'")
    points: list[tuple[float, float]] = []
    for part in parts:
        coords = [item.strip() for item in part.split(",")]
        if len(coords) != 2:
            raise ValueError(f"Invalid 2D point '{part}'; expected 'x,y'")
        x_val = float(coords[0])
        y_val = float(coords[1])
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            raise ValueError(f"Non-finite coordinate in '{part}'")
        points.append((x_val, y_val))
    return points


def save_court_calibration(calibration: CourtCalibration, output_path: str | Path) -> Path:
    """Persist a ``CourtCalibration`` as UTF-8 JSON."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps(calibration.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return dst


def load_court_calibration(path: str | Path) -> CourtCalibration:
    """Load and validate a ``CourtCalibration`` JSON file."""
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Court calibration JSON must be an object")
    required = {
        "match_id",
        "video_width",
        "video_height",
        "world_points",
        "image_points",
        "h_world_to_image",
        "h_image_to_world",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Court calibration JSON missing fields: {missing}")

    h_w2i = np.asarray(payload["h_world_to_image"], dtype=np.float64)
    h_i2w = np.asarray(payload["h_image_to_world"], dtype=np.float64)
    if h_w2i.shape != (3, 3) or h_i2w.shape != (3, 3):
        raise ValueError("Homography matrices must have shape 3x3")
    return CourtCalibration(
        match_id=str(payload["match_id"]),
        video_width=int(payload["video_width"]),
        video_height=int(payload["video_height"]),
        world_points=tuple((float(p[0]), float(p[1])) for p in payload["world_points"]),
        image_points=tuple((float(p[0]), float(p[1])) for p in payload["image_points"]),
        h_world_to_image=_matrix_to_tuple(h_w2i),
        h_image_to_world=_matrix_to_tuple(h_i2w),
    )


def render_court_overlay(
    frame: np.ndarray,
    calibration: CourtCalibration,
) -> np.ndarray:
    """Draw canonical 9m x 18m court lines (baselines, 3m lines, centerline, sidelines) on a BGR frame."""
    import cv2

    canvas = frame.copy()

    def _pt(x_m: float, y_m: float) -> tuple[int, int]:
        x_px, y_px = calibration.court_to_image(x_m, y_m)
        return (round(x_px), round(y_px))

    horizontal_lines = (
        (0.0, (0, 255, 0), 3),
        (COURT_NET_Y_METERS - COURT_ATTACK_LINE_OFFSET_METERS, (0, 255, 255), 2),
        (COURT_NET_Y_METERS, (0, 0, 255), 3),
        (COURT_NET_Y_METERS + COURT_ATTACK_LINE_OFFSET_METERS, (0, 255, 255), 2),
        (COURT_LENGTH_METERS, (0, 255, 0), 3),
    )
    for y_m, color, thickness in horizontal_lines:
        cv2.line(canvas, _pt(0.0, y_m), _pt(COURT_WIDTH_METERS, y_m), color, thickness)
    for x_m in (0.0, COURT_WIDTH_METERS):
        cv2.line(canvas, _pt(x_m, 0.0), _pt(x_m, COURT_LENGTH_METERS), (0, 255, 0), 3)
    return canvas
