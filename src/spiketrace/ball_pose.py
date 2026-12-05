"""Multi-frame volleyball ball tracking (VballNet / RAVEL-VB-013) and 2D pose extraction."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BALL_POSE_CACHE_VERSION = 1
DEFAULT_MAX_POSE_PEOPLE = 16
DEFAULT_RAVEL_MAX_QUERIES = 24


@dataclass(frozen=True)
class BallPoseSegmentCache:
    """Cached per-frame ball trajectories, 2D player skeletons, and optional RAVEL touch scores."""

    timestamps: np.ndarray          # (N,) float64 seconds
    eff_fps: float
    pose_stride: int
    video_width: int
    video_height: int
    ball_v4c: np.ndarray            # (N, 3) float32 [x_px, y_px, conf]
    ball_grid: np.ndarray           # (N, 4) float32 [x_px, y_px, conf, radius_px]
    ball_ravel: np.ndarray          # (N, 3) float32 [x_px, y_px, conf]
    pose_boxes: np.ndarray          # (N_pose, M, 5) float32 [x1, y1, x2, y2, conf]
    pose_kpts: np.ndarray           # (N_pose, M, 17, 3) float32 [x, y, conf]
    ravel_players: np.ndarray       # (N, Q, 6) float32 [x1, y1, x2, y2, score, touch_prob]

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)


def save_ball_pose_cache(cache: BallPoseSegmentCache, path: str | Path) -> Path:
    """Save a ``BallPoseSegmentCache`` to a compressed ``.npz`` archive."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        cache_version=np.array(BALL_POSE_CACHE_VERSION, dtype=np.int32),
        timestamps=np.asarray(cache.timestamps, dtype=np.float64),
        eff_fps=np.array(cache.eff_fps, dtype=np.float32),
        pose_stride=np.array(cache.pose_stride, dtype=np.int32),
        video_wh=np.array([cache.video_width, cache.video_height], dtype=np.int32),
        ball_v4c=np.asarray(cache.ball_v4c, dtype=np.float32),
        ball_grid=np.asarray(cache.ball_grid, dtype=np.float32),
        ball_ravel=np.asarray(cache.ball_ravel, dtype=np.float32),
        pose_boxes=np.asarray(cache.pose_boxes, dtype=np.float32),
        pose_kpts=np.asarray(cache.pose_kpts, dtype=np.float32),
        ravel_players=np.asarray(cache.ravel_players, dtype=np.float32),
    )
    return dst


def load_ball_pose_cache(path: str | Path) -> BallPoseSegmentCache:
    """Load a ``BallPoseSegmentCache`` from a ``.npz`` archive."""
    with np.load(Path(path)) as data:
        video_wh = data["video_wh"]
        return BallPoseSegmentCache(
            timestamps=np.asarray(data["timestamps"], dtype=np.float64),
            eff_fps=float(data["eff_fps"]),
            pose_stride=int(data["pose_stride"]),
            video_width=int(video_wh[0]),
            video_height=int(video_wh[1]),
            ball_v4c=np.asarray(data["ball_v4c"], dtype=np.float32),
            ball_grid=np.asarray(data["ball_grid"], dtype=np.float32),
            ball_ravel=np.asarray(data["ball_ravel"], dtype=np.float32),
            pose_boxes=np.asarray(data["pose_boxes"], dtype=np.float32),
            pose_kpts=np.asarray(data["pose_kpts"], dtype=np.float32),
            ravel_players=np.asarray(data["ravel_players"], dtype=np.float32),
        )


def smooth_ball_tracks(
    xy_norm: np.ndarray,
    *,
    max_step_norm: float = 0.075,
    max_gap_frames: int = 4,
    min_track_points: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment normalized ``[0, 1]`` ball points into smooth flight tracks and interpolate short gaps.

    Isolated jumps and tiny track fragments shorter than ``min_track_points`` are cleared to ``NaN``
    with ``track_id = -1``.
    """
    xy = np.asarray(xy_norm, dtype=np.float32).copy()
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy_norm must have shape (N, 2)")
    n = len(xy)
    track_id = np.full(n, -1, dtype=np.int32)
    valid = np.where(~np.isnan(xy[:, 0]) & ~np.isnan(xy[:, 1]))[0]
    if len(valid) == 0:
        return xy, track_id

    cur_tid = 0
    for k, idx in enumerate(valid):
        if k == 0:
            track_id[idx] = cur_tid
        else:
            prev = valid[k - 1]
            dt = int(idx - prev)
            dist = float(np.hypot(xy[idx, 0] - xy[prev, 0], xy[idx, 1] - xy[prev, 1]))
            if dt <= max_gap_frames and dist <= max_step_norm * dt:
                track_id[idx] = cur_tid
            else:
                cur_tid += 1
                track_id[idx] = cur_tid

    counts: dict[int, int] = {}
    for tid in track_id.tolist():
        if tid >= 0:
            counts[tid] = counts.get(tid, 0) + 1
    for idx in range(n):
        tid = int(track_id[idx])
        if tid >= 0 and counts[tid] < min_track_points:
            xy[idx] = np.nan
            track_id[idx] = -1

    valid = np.where(~np.isnan(xy[:, 0]) & ~np.isnan(xy[:, 1]))[0]
    for k in range(len(valid) - 1):
        i0, i1 = int(valid[k]), int(valid[k + 1])
        gap = i1 - i0
        if track_id[i0] == track_id[i1] and 1 < gap <= max_gap_frames:
            for step in range(1, gap):
                alpha = step / gap
                xy[i0 + step] = (1.0 - alpha) * xy[i0] + alpha * xy[i1]
                track_id[i0 + step] = track_id[i0]

    return xy, track_id


def fuse_ball_tracks(
    *,
    video_width: int,
    video_height: int,
    ball_v4c: np.ndarray | None = None,
    ball_grid: np.ndarray | None = None,
    ball_ravel: np.ndarray | None = None,
    v4c_threshold: float = 0.50,
    grid_threshold: float = 0.52,
    ravel_threshold: float = 0.40,
    agreement_radius_norm: float = 0.03,
    max_step_norm: float = 0.075,
    max_gap_frames: int = 4,
    min_track_points: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse 1-3 ball detectors into a single normalized ``[0, 1]`` smooth ball trajectory."""
    arrays = [arr for arr in (ball_v4c, ball_grid, ball_ravel) if arr is not None]
    if not arrays:
        raise ValueError("At least one ball track array must be provided")
    n = len(arrays[0])
    if any(len(arr) != n for arr in arrays):
        raise ValueError("All ball track arrays must share the same frame length")
    if video_width <= 0 or video_height <= 0:
        raise ValueError("video_width and video_height must be positive")

    w_f = float(video_width)
    h_f = float(video_height)
    xy_raw = np.full((n, 2), np.nan, dtype=np.float32)

    for idx in range(n):
        candidates: list[tuple[float, float, float]] = []
        if ball_ravel is not None and float(ball_ravel[idx, 2]) >= ravel_threshold:
            candidates.append(
                (float(ball_ravel[idx, 0]) / w_f, float(ball_ravel[idx, 1]) / h_f, float(ball_ravel[idx, 2]) * 1.05)
            )
        if ball_grid is not None and float(ball_grid[idx, 2]) >= grid_threshold:
            candidates.append(
                (float(ball_grid[idx, 0]) / w_f, float(ball_grid[idx, 1]) / h_f, float(ball_grid[idx, 2]))
            )
        if ball_v4c is not None and float(ball_v4c[idx, 2]) >= v4c_threshold:
            candidates.append(
                (float(ball_v4c[idx, 0]) / w_f, float(ball_v4c[idx, 1]) / h_f, float(ball_v4c[idx, 2]))
            )
        if not candidates:
            continue

        agreed = False
        for a in range(len(candidates)):
            for b in range(a + 1, len(candidates)):
                dist = float(np.hypot(candidates[a][0] - candidates[b][0], candidates[a][1] - candidates[b][1]))
                if dist <= agreement_radius_norm:
                    xy_raw[idx] = [
                        0.5 * (candidates[a][0] + candidates[b][0]),
                        0.5 * (candidates[a][1] + candidates[b][1]),
                    ]
                    agreed = True
                    break
            if agreed:
                break
        if not agreed:
            candidates.sort(key=lambda item: -item[2])
            xy_raw[idx] = [candidates[0][0], candidates[0][1]]

    return smooth_ball_tracks(
        xy_raw,
        max_step_norm=max_step_norm,
        max_gap_frames=max_gap_frames,
        min_track_points=min_track_points,
    )


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


class VballNetRunner:
    """OpenCV-DNN runner for MIT-licensed VballNet ONNX models (heatmap V4c or grid V2b/V3)."""

    def __init__(self, model_path: str | Path) -> None:
        import cv2

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"VballNet ONNX model not found: {self.model_path}")
        meta_path = self.model_path.with_suffix(".json")
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        name_low = self.model_path.name.lower()
        self.family = str(meta.get("family") or ("grid" if "grid" in name_low else "heatmap"))
        input_shape = meta.get("input_shape")
        if isinstance(input_shape, list) and len(input_shape) == 4:
            self.seq = int(input_shape[1])
            self.input_height = int(input_shape[2])
            self.input_width = int(input_shape[3])
        elif self.family == "grid":
            self.seq = 9
            self.input_height = 432
            self.input_width = 768
        else:
            self.seq = 9
            self.input_height = 288
            self.input_width = 512

        output_shape = meta.get("output_shape")
        if self.family == "grid":
            if isinstance(output_shape, list) and len(output_shape) == 4:
                self.planes = int(output_shape[1]) // self.seq
                self.grid_rows = int(output_shape[2])
                self.grid_cols = int(output_shape[3])
            else:
                self.planes = 4
                self.grid_rows = 27
                self.grid_cols = 48
        else:
            self.planes = int(meta.get("planes_per_frame", 2))
            self.grid_rows = 0
            self.grid_cols = 0

        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def predict_frames(
        self,
        bgr_frames: Sequence[np.ndarray],
        *,
        video_width: int,
        video_height: int,
        min_confidence: float = 0.40,
    ) -> np.ndarray:
        """Run 9-frame chunked inference over BGR frames.

        Returns ``(N, 3)`` ``[x_px, y_px, conf]`` for heatmap models and
        ``(N, 4)`` ``[x_px, y_px, conf, radius_px]`` for grid models.
        """
        import cv2

        n = len(bgr_frames)
        cols = 4 if self.family == "grid" else 3
        out_arr = np.zeros((n, cols), dtype=np.float32)
        if n == 0:
            return out_arr

        pad = (self.seq - (n % self.seq)) % self.seq
        padded = list(bgr_frames) + [bgr_frames[-1]] * pad

        for start in range(0, len(padded), self.seq):
            chunk = padded[start : start + self.seq]
            inp = np.stack(
                [
                    cv2.resize(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                        (self.input_width, self.input_height),
                    ).astype(np.float32)
                    / 255.0
                    for frame in chunk
                ],
                axis=0,
            )[None]
            self.net.setInput(inp)
            raw = self.net.forward()

            if self.family == "grid":
                grid = raw[0].reshape(self.seq, self.planes, self.grid_rows, self.grid_cols)
                for k in range(self.seq):
                    idx = start + k
                    if idx >= n:
                        break
                    conf = grid[k, 0]
                    best_conf = float(conf.max())
                    if best_conf >= min_confidence:
                        flat = int(np.argmax(conf))
                        r, c = divmod(flat, self.grid_cols)
                        x_px = (c + float(grid[k, 1, r, c])) * (video_width / self.grid_cols)
                        y_px = (r + float(grid[k, 2, r, c])) * (video_height / self.grid_rows)
                        rad_px = float(grid[k, 3, r, c]) * video_width if self.planes >= 4 else 0.0
                        out_arr[idx] = [
                            float(np.clip(x_px, 0.0, video_width - 1.0)),
                            float(np.clip(y_px, 0.0, video_height - 1.0)),
                            best_conf,
                            rad_px,
                        ]
                    else:
                        out_arr[idx, 2] = best_conf
            else:
                for k in range(self.seq):
                    idx = start + k
                    if idx >= n:
                        break
                    hm = raw[0, k]
                    best_conf = float(hm.max())
                    if best_conf >= min_confidence:
                        yy, xx = np.unravel_index(int(np.argmax(hm)), hm.shape)
                        out_arr[idx] = [
                            float(xx) * video_width / self.input_width,
                            float(yy) * video_height / self.input_height,
                            best_conf,
                        ]
                    else:
                        out_arr[idx, 2] = best_conf

        return out_arr


class RavelVBRunner:
    """ONNX Runtime runner for MIT-licensed RAVEL-VB-013 (players + ball + Touch head)."""

    def __init__(self, model_path: str | Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "RAVEL-VB-013 inference requires 'onnxruntime'. Install it via `pip install onnxruntime`."
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"RAVEL-VB ONNX model not found: {self.model_path}")
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"RAVEL-VB metadata JSON not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = meta["config"]
        self.input_width = int(cfg["image_width"])
        self.input_height = int(cfg["image_height"])
        self.clip_length = int(cfg["clip_length"])

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = str(meta.get("input_name", "frames"))
        available_outs = {item.name for item in self.session.get_outputs()}
        self.has_action = "action_logits" in available_outs
        self.has_ball = "ball_grid" in available_outs
        self.output_names = ["logits", "boxes"]
        if self.has_ball:
            self.output_names.append("ball_grid")
        if self.has_action:
            self.output_names.append("action_logits")

    def predict_frames(
        self,
        bgr_frames: Sequence[np.ndarray],
        *,
        video_width: int,
        video_height: int,
        clip_stride: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run RAVEL-VB-013 inference over BGR frames.

        Returns:
            ``players``: ``(N, Q, 6)`` float32 ``[x1, y1, x2, y2, player_score, touch_prob]`` in px.
            ``ball``: ``(N, 3)`` float32 ``[x_px, y_px, ball_score]`` in px.
        """
        import cv2

        n = len(bgr_frames)
        players_out = np.zeros((n, DEFAULT_RAVEL_MAX_QUERIES, 6), dtype=np.float32)
        ball_out = np.zeros((n, 3), dtype=np.float32)
        if n == 0:
            return players_out, ball_out

        stride = self.clip_length if clip_stride is None else max(1, min(int(clip_stride), self.clip_length))

        def _prep_frame(frame: np.ndarray) -> np.ndarray:
            return (
                cv2.cvtColor(
                    cv2.resize(frame, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                .transpose(2, 0, 1)
                .astype(np.float32)
                / 255.0
            )

        # Track best confidence per frame when overlapping clips are used
        filled = np.zeros(n, dtype=bool)
        starts = list(range(0, max(1, n - self.clip_length + 1), stride))
        if starts[-1] + self.clip_length < n:
            starts.append(max(0, n - self.clip_length))

        for start in starts:
            raw_chunk = list(bgr_frames[start : start + self.clip_length])
            while len(raw_chunk) < self.clip_length:
                raw_chunk.append(raw_chunk[-1])
            clip = np.stack([_prep_frame(f) for f in raw_chunk], axis=0)[None]
            raw_outs = self.session.run(self.output_names, {self.input_name: clip})
            out_map = dict(zip(self.output_names, raw_outs, strict=True))

            logits = out_map["logits"][0]
            boxes = out_map["boxes"][0]
            act_probs = (
                np.exp(out_map["action_logits"][0].astype(np.float64))
                if self.has_action
                else None
            )
            ball_grid = out_map["ball_grid"][0] if self.has_ball else None
            num_q = min(DEFAULT_RAVEL_MAX_QUERIES, logits.shape[1])

            for k in range(self.clip_length):
                fi = start + k
                if fi >= n:
                    break
                # For overlapping clips, prefer interior frames over boundary frames
                is_interior = 1 <= k <= self.clip_length - 2
                if filled[fi] and not is_interior:
                    continue

                p_scores = _softmax(logits[k])[:num_q, 1]
                cxcywh = boxes[k, :num_q]
                x1 = np.clip(cxcywh[:, 0] - cxcywh[:, 2] * 0.5, 0.0, 1.0) * video_width
                y1 = np.clip(cxcywh[:, 1] - cxcywh[:, 3] * 0.5, 0.0, 1.0) * video_height
                x2 = np.clip(cxcywh[:, 0] + cxcywh[:, 2] * 0.5, 0.0, 1.0) * video_width
                y2 = np.clip(cxcywh[:, 1] + cxcywh[:, 3] * 0.5, 0.0, 1.0) * video_height
                touch_p = act_probs[k, :num_q, 0] if act_probs is not None else np.zeros(num_q)

                players_out[fi, :num_q, 0] = x1
                players_out[fi, :num_q, 1] = y1
                players_out[fi, :num_q, 2] = x2
                players_out[fi, :num_q, 3] = y2
                players_out[fi, :num_q, 4] = p_scores
                players_out[fi, :num_q, 5] = touch_p

                if ball_grid is not None:
                    bg = ball_grid[k]
                    conf = bg[0]
                    flat = int(conf.argmax())
                    bscore = float(conf.flat[flat])
                    r, c = np.unravel_index(flat, conf.shape)
                    bx = (c + float(bg[1, r, c])) / conf.shape[1] * video_width
                    by = (r + float(bg[2, r, c])) / conf.shape[0] * video_height
                    ball_out[fi] = [bx, by, bscore]

                filled[fi] = True

        return players_out, ball_out


def extract_segment_ball_pose(
    video_path: str | Path,
    *,
    start_seconds: float,
    end_seconds: float,
    v4c_model_path: str | Path | None = None,
    grid_model_path: str | Path | None = None,
    ravel_model_path: str | Path | None = None,
    pose_model_path: str | Path | None = None,
    target_fps: float = 30.0,
    pose_stride: int = 2,
    pose_imgsz: int = 960,
    pose_batch_size: int = 16,
    pose_device: str = "0",
    ravel_clip_stride: int | None = None,
) -> BallPoseSegmentCache:
    """Decode a video interval sequentially and extract cached ball + 2D pose + RAVEL tracks."""
    import cv2

    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")
    if pose_stride <= 0:
        raise ValueError("pose_stride must be positive")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, round(fps / max(target_fps, 1.0)))
        eff_fps = fps / step

        f_start = max(0, round(start_seconds * fps))
        f_end = round(end_seconds * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        cur = f_start
        while cur < f_end:
            ok, frame = cap.read()
            if not ok:
                break
            if (cur - f_start) % step == 0:
                frames.append(frame)
                timestamps.append(cur / fps)
            cur += 1
    finally:
        cap.release()

    n = len(frames)
    ball_v4c = np.zeros((n, 3), dtype=np.float32)
    ball_grid = np.zeros((n, 4), dtype=np.float32)
    ball_ravel = np.zeros((n, 3), dtype=np.float32)
    ravel_players = np.zeros((n, DEFAULT_RAVEL_MAX_QUERIES, 6), dtype=np.float32)

    if v4c_model_path is not None and n > 0:
        ball_v4c = VballNetRunner(v4c_model_path).predict_frames(
            frames, video_width=width, video_height=height
        )
    if grid_model_path is not None and n > 0:
        ball_grid = VballNetRunner(grid_model_path).predict_frames(
            frames, video_width=width, video_height=height
        )
    if ravel_model_path is not None and n > 0:
        ravel_players, ball_ravel = RavelVBRunner(ravel_model_path).predict_frames(
            frames,
            video_width=width,
            video_height=height,
            clip_stride=ravel_clip_stride,
        )

    pose_frames = frames[::pose_stride]
    n_pose = len(pose_frames)
    pose_boxes = np.zeros((n_pose, DEFAULT_MAX_POSE_PEOPLE, 5), dtype=np.float32)
    pose_kpts = np.zeros((n_pose, DEFAULT_MAX_POSE_PEOPLE, 17, 3), dtype=np.float32)

    if pose_model_path is not None and n_pose > 0:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO-Pose extraction requires 'ultralytics'. Install it via `pip install ultralytics`."
            ) from exc

        pose_model = YOLO(str(pose_model_path))
        use_half = pose_device != "cpu"
        for start in range(0, n_pose, pose_batch_size):
            batch = pose_frames[start : start + pose_batch_size]
            results = pose_model.predict(
                batch,
                imgsz=pose_imgsz,
                conf=0.25,
                device=pose_device,
                half=use_half,
                verbose=False,
            )
            for offset, res in enumerate(results):
                fi = start + offset
                if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                    continue
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                boxes_conf = res.boxes.conf.cpu().numpy()
                kpts_data = res.keypoints.data.cpu().numpy()
                order = np.argsort(-boxes_conf)[:DEFAULT_MAX_POSE_PEOPLE]
                count = len(order)
                pose_boxes[fi, :count, :4] = boxes_xyxy[order]
                pose_boxes[fi, :count, 4] = boxes_conf[order]
                pose_kpts[fi, :count] = kpts_data[order]

    return BallPoseSegmentCache(
        timestamps=np.asarray(timestamps, dtype=np.float64),
        eff_fps=float(eff_fps),
        pose_stride=int(pose_stride),
        video_width=width,
        video_height=height,
        ball_v4c=ball_v4c,
        ball_grid=ball_grid,
        ball_ravel=ball_ravel,
        pose_boxes=pose_boxes,
        pose_kpts=pose_kpts,
        ravel_players=ravel_players,
    )
