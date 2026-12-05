"""Lightweight 9m x 18m court-normalized ball + 2D pose contact action classifier."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .ball_pose import BallPoseSegmentCache, fuse_ball_tracks
from .constants import UNDERHAND_PASS_LABEL
from .contacts import BallContact, fit_ball_velocity
from .court import COURT_NET_Y_METERS, CourtCalibration
from .events import (
    ActionEvent,
    RallyStateMachineConfig,
    RallyStateMachineResult,
    apply_rally_state_machine,
    seconds_to_milliseconds,
)

CONTACT_ACTION_LABELS: tuple[str, ...] = (
    "serve",
    UNDERHAND_PASS_LABEL,
    "set",
    "attack",
    "block",
)
CONTACT_FEATURE_DIM = 28
CONTACT_CLASSIFIER_FORMAT_VERSION = 1


def _angle_cos(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def extract_contact_features(
    ball_xy_norm: np.ndarray,
    ball_track_id: np.ndarray,
    pose_boxes: np.ndarray,
    pose_kpts: np.ndarray,
    *,
    video_width: int,
    video_height: int,
    calibration: CourtCalibration,
    team_side: str,
    fps_ball: float = 30.0,
    anchor_ball_index: int | None = None,
) -> np.ndarray:
    """Extract a 28-dim gym-, resolution-, and court-side-invariant feature vector for a contact clip."""
    if team_side not in ("near", "far"):
        raise ValueError(f"team_side must be 'near' or 'far', got {team_side!r}")
    n_b = len(ball_xy_norm)
    n_p = len(pose_boxes)
    if n_b == 0 or n_p == 0:
        return np.zeros(CONTACT_FEATURE_DIM, dtype=np.float32)

    w_f = float(video_width)
    h_f = float(video_height)
    valid_mask = ~np.isnan(ball_xy_norm[:, 0])
    ball_cov = float(valid_mask.mean())
    net_sign = -1.0 if team_side == "near" else 1.0

    g_norm = 0.50
    dv_arr = np.zeros(n_b, dtype=np.float32)
    v_pre_arr = np.zeros((n_b, 2), dtype=np.float32)
    v_post_arr = np.zeros((n_b, 2), dtype=np.float32)
    for i in range(3, n_b - 3):
        if int(ball_track_id[i]) < 0:
            continue
        vp = fit_ball_velocity(ball_xy_norm, ball_track_id, i, -1, fps=fps_ball, window_frames=5, min_points=2)
        vq = fit_ball_velocity(ball_xy_norm, ball_track_id, i, +1, fps=fps_ball, window_frames=5, min_points=2)
        if vp is None or vq is None:
            continue
        v_pre_arr[i] = vp
        v_post_arr[i] = vq
        dv_arr[i] = float(np.linalg.norm((vq - vp) - np.array([0.0, g_norm * (5.0 / fps_ball)])))

    best_score = -1.0
    best_fi = n_p // 2
    best_m = -1
    best_dnorm = 3.0
    best_rel_y = 0.4
    best_rel_x = 0.0
    best_cxy = (4.5, 13.5 if team_side == "near" else 4.5)

    if anchor_ball_index is not None:
        c0 = int(np.clip(round(anchor_ball_index * n_p / n_b), 0, n_p - 1))
        fi_candidates = [f for f in (c0, c0 - 1, c0 + 1) if 0 <= f < n_p]
    else:
        fi_candidates = list(range(n_p))

    for fi in fi_candidates:
        bi = (
            int(np.clip(anchor_ball_index, 0, n_b - 1))
            if anchor_ball_index is not None
            else min(n_b - 1, round((fi + 0.5) * n_b / n_p))
        )
        has_ball = not np.isnan(ball_xy_norm[bi, 0])
        bx_px = float(ball_xy_norm[bi, 0]) * w_f if has_ball else -1.0
        by_px = float(ball_xy_norm[bi, 1]) * h_f if has_ball else -1.0
        loc_dv = float(dv_arr[max(0, bi - 3) : min(n_b, bi + 4)].max())

        for m in range(pose_boxes.shape[1]):
            if float(pose_boxes[fi, m, 4]) < 0.25:
                continue
            x1, y1, x2, y2 = (float(pose_boxes[fi, m, k]) for k in range(4))
            ph = max(y2 - y1, 30.0)
            try:
                cx_m, cy_m = calibration.image_to_court(0.5 * (x1 + x2), y2)
            except ValueError:
                continue
            in_x = -2.0 <= cx_m <= 11.0
            in_y = (8.3 <= cy_m <= 21.5) if team_side == "near" else (-3.5 <= cy_m <= 9.7)
            if not (in_x and in_y):
                continue
            if has_ball:
                cand_pts = [(0.5 * (x1 + x2), y1 + 0.35 * ph)]
                for kid in (0, 5, 6, 7, 8, 9, 10):
                    if float(pose_kpts[fi, m, kid, 2]) >= 0.25:
                        cand_pts.append((float(pose_kpts[fi, m, kid, 0]), float(pose_kpts[fi, m, kid, 1])))
                raw_d = min(float(np.hypot(bx_px - px, by_px - py)) for px, py in cand_pts)
                box_d = float(np.hypot(max(x1 - bx_px, 0.0, bx_px - x2), max(y1 - by_px, 0.0, by_px - y2)))
                dn = min(raw_d, box_d) / ph
                sal = (loc_dv + 0.30) / (0.30 + dn)
                if sal > best_score:
                    best_score = sal
                    best_fi = fi
                    best_m = m
                    best_dnorm = dn
                    best_rel_y = float(np.clip((by_px - y1) / ph, -1.5, 2.0))
                    best_rel_x = float(np.clip((bx_px - 0.5 * (x1 + x2)) / ph, -2.0, 2.0))
                    best_cxy = (cx_m, cy_m)

    # Link acting player outward from contact frame
    track_boxes = np.zeros((n_p, 5), dtype=np.float32)
    track_kpts = np.zeros((n_p, 17, 3), dtype=np.float32)
    if best_m >= 0:
        track_boxes[best_fi] = pose_boxes[best_fi, best_m]
        track_kpts[best_fi] = pose_kpts[best_fi, best_m]

        def _link_step(ff: int, ft: int) -> None:
            ref = track_boxes[ff]
            if float(ref[4]) < 0.25:
                return
            rx = 0.5 * (float(ref[0]) + float(ref[2]))
            ry = 0.5 * (float(ref[1]) + float(ref[3]))
            rh = max(float(ref[3]) - float(ref[1]), 30.0)
            best_j = -1
            best_dist = 1.2 * rh
            for j in range(pose_boxes.shape[1]):
                if float(pose_boxes[ft, j, 4]) < 0.20:
                    continue
                cx = 0.5 * (float(pose_boxes[ft, j, 0]) + float(pose_boxes[ft, j, 2]))
                cy = 0.5 * (float(pose_boxes[ft, j, 1]) + float(pose_boxes[ft, j, 3]))
                dist = float(np.hypot(cx - rx, cy - ry))
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
            if best_j >= 0:
                track_boxes[ft] = pose_boxes[ft, best_j]
                track_kpts[ft] = pose_kpts[ft, best_j]

        for f in range(best_fi, n_p - 1):
            _link_step(f, f + 1)
        for f in range(best_fi, 0, -1):
            _link_step(f, f - 1)

    bi_star = (
        int(np.clip(anchor_ball_index, 0, n_b - 1))
        if anchor_ball_index is not None
        else min(n_b - 1, round((best_fi + 0.5) * n_b / n_p))
    )
    lo_b, hi_b = max(0, bi_star - 4), min(n_b, bi_star + 5)
    loc_idx = lo_b + int(np.argmax(dv_arr[lo_b:hi_b])) if hi_b > lo_b else bi_star
    contact_dv = float(dv_arr[loc_idx])
    vp = v_pre_arr[loc_idx]
    vq = v_post_arr[loc_idx]
    spd_pre = float(np.linalg.norm(vp))
    spd_post = float(np.linalg.norm(vq))
    spd_ratio = float(np.clip(spd_post / (spd_pre + 0.10), 0.0, 6.0))
    cos_turn = (
        float(np.dot(vp, vq) / (spd_pre * spd_post + 1e-5))
        if (spd_pre > 0.05 and spd_post > 0.05)
        else 0.0
    )
    vy_pre = float(vp[1])
    vy_post = float(vq[1])
    v_pre_net = float(vp[1] * net_sign)
    v_post_net = float(vq[1] * net_sign)

    post_pts = ball_xy_norm[bi_star : min(n_b, bi_star + 10)]
    post_valid = post_pts[~np.isnan(post_pts[:, 0])]
    if len(post_valid) >= 2 and not np.isnan(ball_xy_norm[bi_star, 1]):
        b_y0 = float(ball_xy_norm[bi_star, 1])
        ball_rise_after = b_y0 - float(np.min(post_valid[:, 1]))
        ball_drop_after = float(np.max(post_valid[:, 1])) - b_y0
    else:
        ball_rise_after = 0.0
        ball_drop_after = 0.0

    dist_from_net_m = calibration.distance_from_net(best_cxy[1])
    court_x_center_m = abs(best_cxy[0] - 4.5)

    p_valid = track_boxes[:, 4] >= 0.20
    if bool(p_valid.any()):
        vb = track_boxes[p_valid]
        phs = np.maximum(vb[:, 3] - vb[:, 1], 30.0)
        pws = np.maximum(vb[:, 2] - vb[:, 0], 15.0)
        med_ph = float(np.median(phs))
        if float(track_boxes[best_fi, 4]) >= 0.20:
            aspect_c = float(
                (track_boxes[best_fi, 2] - track_boxes[best_fi, 0])
                / max(float(track_boxes[best_fi, 3] - track_boxes[best_fi, 1]), 30.0)
            )
        else:
            aspect_c = float(np.median(pws / phs))
        jump_norm = float(np.clip((float(np.max(vb[:, 3])) - float(np.min(vb[:, 3]))) / med_ph, 0.0, 1.5))
        max_ph = max(float(np.max(phs)), 30.0)
        stand_top = float(np.max(vb[:, 3])) - max_ph
        by_star = (
            float(ball_xy_norm[bi_star, 1]) * h_f
            if not np.isnan(ball_xy_norm[bi_star, 1])
            else stand_top + 0.4 * med_ph
        )
        ball_rel_standing_y = float(np.clip((by_star - stand_top) / max_ph, -1.5, 2.0))

        w_head: list[float] = []
        w_sh: list[float] = []
        w_dist: list[float] = []
        w_asym: list[float] = []
        elb: list[float] = []
        kne: list[float] = []
        for fi in range(n_p):
            if float(track_boxes[fi, 4]) < 0.20:
                continue
            kp = track_kpts[fi]
            y1, y2 = float(track_boxes[fi, 1]), float(track_boxes[fi, 3])
            ph = max(y2 - y1, 30.0)
            hy = float(kp[0, 1]) if float(kp[0, 2]) >= 0.25 else (y1 + 0.12 * ph)
            sh_ys = [float(kp[k, 1]) for k in (5, 6) if float(kp[k, 2]) >= 0.25]
            sh_y = float(np.mean(sh_ys)) if sh_ys else (y1 + 0.25 * ph)
            wys = [float(kp[k, 1]) for k in (9, 10) if float(kp[k, 2]) >= 0.25]
            if wys:
                w_head.append((hy - min(wys)) / ph)
                w_sh.append((sh_y - min(wys)) / ph)
            if float(kp[9, 2]) >= 0.25 and float(kp[10, 2]) >= 0.25:
                w_dist.append(float(np.linalg.norm(kp[9, :2] - kp[10, :2]) / ph))
                w_asym.append(float(abs(float(kp[9, 1]) - float(kp[10, 1])) / ph))
            for s_id, e_id, w_id in ((5, 7, 9), (6, 8, 10)):
                if float(kp[s_id, 2]) >= 0.25 and float(kp[e_id, 2]) >= 0.25 and float(kp[w_id, 2]) >= 0.25:
                    elb.append(_angle_cos(kp[s_id, :2], kp[e_id, :2], kp[w_id, :2]))
            for h_id, k_id, a_id in ((11, 13, 15), (12, 14, 16)):
                if float(kp[h_id, 2]) >= 0.25 and float(kp[k_id, 2]) >= 0.25 and float(kp[a_id, 2]) >= 0.25:
                    kne.append(_angle_cos(kp[h_id, :2], kp[k_id, :2], kp[a_id, :2]))
        max_wh = float(np.max(w_head)) if w_head else -0.3
        max_ws = float(np.max(w_sh)) if w_sh else -0.2
        min_wd = float(np.min(w_dist)) if w_dist else 0.4
        max_wa = float(np.max(w_asym)) if w_asym else 0.1
        mean_elb = float(np.mean(elb)) if elb else 0.0
        mean_kne = float(np.mean(kne)) if kne else -0.5
    else:
        aspect_c, jump_norm, ball_rel_standing_y = 0.45, 0.0, best_rel_y
        max_wh, max_ws, min_wd, max_wa, mean_elb, mean_kne = -0.3, -0.2, 0.4, 0.1, 0.0, -0.5

    feat = np.array(
        [
            ball_cov,
            float(np.clip(best_dnorm, 0.0, 3.0)),
            best_rel_y,
            ball_rel_standing_y,
            abs(best_rel_x),
            contact_dv,
            spd_pre,
            spd_post,
            spd_ratio,
            cos_turn,
            vy_pre,
            vy_post,
            v_pre_net,
            v_post_net,
            ball_rise_after,
            ball_drop_after,
            float(np.clip(dist_from_net_m / 9.0, 0.0, 1.5)),
            float(np.clip(court_x_center_m / 4.5, 0.0, 1.5)),
            1.0 if dist_from_net_m >= 7.8 else 0.0,
            1.0 if dist_from_net_m <= 2.2 else 0.0,
            aspect_c,
            jump_norm,
            max_wh,
            max_ws,
            min_wd,
            max_wa,
            mean_elb,
            mean_kne,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=5.0, neginf=-5.0)


class ContactActionMLP(nn.Module):
    """Compact LayerNorm-MLP classifier over 28-dim court/ball/pose features."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32, dropout: float = 0.35) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class ContactClassifierBundle:
    """Serializable multi-seed ensemble of ``ContactActionMLP`` classifiers."""

    labels: tuple[str, ...]
    input_dim: int
    hidden_dim: int
    dropout: float
    feature_mean: np.ndarray
    feature_std: np.ndarray
    state_dicts: tuple[dict[str, torch.Tensor], ...]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape ``(N, C)`` for feature matrix ``(N, D)``."""
        x_arr = np.asarray(features, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected feature dim {self.input_dim}, got {x_arr.shape[1]}")
        x_norm = np.clip((x_arr - self.feature_mean) / self.feature_std, -5.0, 5.0)
        x_tensor = torch.tensor(x_norm, dtype=torch.float32)

        probs_sum = np.zeros((len(x_arr), len(self.labels)), dtype=np.float32)
        for state in self.state_dicts:
            model = ContactActionMLP(
                input_dim=self.input_dim,
                num_classes=len(self.labels),
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
            )
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                probs_sum += torch.softmax(model(x_tensor), dim=-1).numpy()
        return probs_sum / max(len(self.state_dicts), 1)


def train_contact_classifier(
    features: np.ndarray,
    labels: Sequence[str],
    *,
    class_labels: Sequence[str] = CONTACT_ACTION_LABELS,
    hidden_dim: int = 32,
    num_seeds: int = 8,
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 5e-2,
    dropout: float = 0.35,
    feature_noise_std: float = 0.08,
) -> ContactClassifierBundle:
    """Train a regularized multi-seed ``ContactClassifierBundle`` on contact feature vectors."""
    x_arr = np.asarray(features, dtype=np.float32)
    if x_arr.ndim != 2 or len(x_arr) == 0:
        raise ValueError("features must be a non-empty 2D array")
    if len(x_arr) != len(labels):
        raise ValueError("features and labels must have the same length")
    label_tuple = tuple(class_labels)
    label_to_idx = {name: idx for idx, name in enumerate(label_tuple)}
    try:
        y_arr = np.array([label_to_idx[name] for name in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unknown label {exc.args[0]!r}; expected one of {label_tuple}") from exc

    mean = x_arr.mean(axis=0, keepdims=True).astype(np.float32)
    std = (x_arr.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    x_norm = np.clip((x_arr - mean) / std, -5.0, 5.0)

    counts = np.bincount(y_arr, minlength=len(label_tuple)).astype(np.float32)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()

    x_tensor = torch.tensor(x_norm, dtype=torch.float32)
    y_tensor = torch.tensor(y_arr, dtype=torch.long)
    w_tensor = torch.tensor(weights, dtype=torch.float32)

    state_dicts: list[dict[str, torch.Tensor]] = []
    for seed in range(max(1, num_seeds)):
        torch.manual_seed(seed)
        model = ContactActionMLP(
            input_dim=x_arr.shape[1],
            num_classes=len(label_tuple),
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss(weight=w_tensor, label_smoothing=0.05)
        for _ in range(max(1, epochs)):
            model.train()
            noisy_x = x_tensor + torch.randn_like(x_tensor) * feature_noise_std if feature_noise_std > 0 else x_tensor
            loss = criterion(model(noisy_x), y_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        state_dicts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    return ContactClassifierBundle(
        labels=label_tuple,
        input_dim=int(x_arr.shape[1]),
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
        feature_mean=mean,
        feature_std=std,
        state_dicts=tuple(state_dicts),
    )


def save_contact_classifier(bundle: ContactClassifierBundle, output_path: str | Path) -> Path:
    """Save a ``ContactClassifierBundle`` checkpoint to disk via ``torch.save``."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CONTACT_CLASSIFIER_FORMAT_VERSION,
        "labels": list(bundle.labels),
        "input_dim": bundle.input_dim,
        "hidden_dim": bundle.hidden_dim,
        "dropout": bundle.dropout,
        "feature_mean": bundle.feature_mean.tolist(),
        "feature_std": bundle.feature_std.tolist(),
        "state_dicts": list(bundle.state_dicts),
    }
    torch.save(payload, dst)
    return dst


def load_contact_classifier(checkpoint_path: str | Path) -> ContactClassifierBundle:
    """Load a ``ContactClassifierBundle`` checkpoint saved by ``save_contact_classifier``."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dicts" not in payload:
        raise ValueError("Invalid contact classifier checkpoint")
    return ContactClassifierBundle(
        labels=tuple(str(x) for x in payload["labels"]),
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
        feature_mean=np.asarray(payload["feature_mean"], dtype=np.float32),
        feature_std=np.asarray(payload["feature_std"], dtype=np.float32),
        state_dicts=tuple(payload["state_dicts"]),
    )


@dataclass(frozen=True)
class ViterbiConfig:
    """Universal volleyball 1-2-3 possession Viterbi sequence decoding parameters."""

    transition_weight: float = 0.7
    same_possession_max_gap_seconds: float = 2.3
    rally_exchange_max_gap_seconds: float = 6.0
    front_court_serve_penalty_m: float = 5.5
    baseline_serve_boost_m: float = 7.5
    back_court_block_penalty_m: float = 3.5


def viterbi_decode_contact_sequence(
    probs: np.ndarray,
    timestamps: Sequence[float],
    court_xys: Sequence[tuple[float, float]],
    *,
    class_labels: Sequence[str] = CONTACT_ACTION_LABELS,
    config: ViterbiConfig | None = None,
) -> list[int]:
    """Decode a rally contact probability sequence using volleyball 1-2-3 possession grammar.

    Expects ``class_labels`` to contain ``serve``, ``underhand_pass``, ``set``, ``attack``,
    and ``block`` (other label sets fall back to argmax).
    """
    n = len(probs)
    if n == 0:
        return []
    if len(timestamps) != n or len(court_xys) != n:
        raise ValueError("probs, timestamps, and court_xys must share the same length")
    label_list = list(class_labels)
    if label_list != list(CONTACT_ACTION_LABELS):
        return [int(np.argmax(probs[i])) for i in range(n)]

    cfg = config or ViterbiConfig()
    tw = float(cfg.transition_weight)
    log_e = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0))

    # Universal within-possession transition log-priors: [serve, underhand_pass, set, attack, block]
    t_same_poss = np.array(
        [
            [-3.0, -0.5, -1.5, -1.5, 0.5],
            [-3.0, -1.2, 1.2, 0.3, -1.0],
            [-3.0, -0.8, -1.5, 1.5, -0.8],
            [-2.5, 0.5, -0.8, -1.5, 0.8],
            [-2.5, 1.0, 0.4, 0.2, -0.2],
        ],
        dtype=np.float64,
    )
    t_exchange = np.array(
        [
            [-2.0, 0.7, -0.5, -0.4, 0.8],
            [-2.0, 0.6, -0.4, -0.4, 0.5],
            [-2.0, 0.6, -0.4, -0.4, 0.5],
            [-2.0, 0.7, -0.4, -0.4, 0.8],
            [-2.0, 0.7, -0.4, -0.4, 0.5],
        ],
        dtype=np.float64,
    )
    start_prior = np.array([0.5, 0.7, -0.4, -0.5, -0.2], dtype=np.float64)

    for idx in range(n):
        dist_net = abs(float(court_xys[idx][1]) - COURT_NET_Y_METERS)
        if dist_net < cfg.front_court_serve_penalty_m:
            log_e[idx, 0] -= 1.8 * tw
        elif dist_net >= cfg.baseline_serve_boost_m:
            log_e[idx, 0] += 0.8 * tw
        if dist_net > cfg.back_court_block_penalty_m:
            log_e[idx, 4] -= 1.5 * tw

    dp = np.full((n, 5), -1e9, dtype=np.float64)
    back = np.zeros((n, 5), dtype=np.int32)
    dp[0] = log_e[0] + tw * start_prior
    for idx in range(1, n):
        dt = float(timestamps[idx]) - float(timestamps[idx - 1])
        if dt <= cfg.same_possession_max_gap_seconds:
            trans = t_same_poss
        elif dt <= cfg.rally_exchange_max_gap_seconds:
            trans = t_exchange
        else:
            trans = np.tile(start_prior, (5, 1))
        for cur_state in range(5):
            scores = dp[idx - 1] + tw * trans[:, cur_state] + log_e[idx, cur_state]
            best_prev = int(np.argmax(scores))
            dp[idx, cur_state] = scores[best_prev]
            back[idx, cur_state] = best_prev

    path = [int(np.argmax(dp[n - 1]))]
    for idx in range(n - 1, 0, -1):
        path.append(int(back[idx, path[-1]]))
    path.reverse()
    return path


def classify_contacts_to_events(
    contacts: Sequence[BallContact],
    cache: BallPoseSegmentCache,
    calibration: CourtCalibration,
    bundle: ContactClassifierBundle,
    *,
    video_id: str,
    model_version: str = "ball-pose-court-v1",
    event_half_window_seconds: float = 0.5,
    ball_window_frames: int = 36,
    pose_window_frames: int = 12,
    visual_probs: np.ndarray | None = None,
    visual_weight: float = 0.5,
    use_viterbi: bool = False,
    viterbi_config: ViterbiConfig | None = None,
    apply_state_machine: bool = True,
    state_machine_config: RallyStateMachineConfig | None = None,
) -> tuple[list[ActionEvent], RallyStateMachineResult | None]:
    """Classify discovered ``BallContact``s into ``ActionEvent``s with optional multimodal fusion,
    1-2-3 possession Viterbi decoding, and rally state machine resolution.
    """
    if not contacts:
        return [], None

    n = cache.num_frames
    xy_norm, track_id = fuse_ball_tracks(
        video_width=cache.video_width,
        video_height=cache.video_height,
        ball_v4c=cache.ball_v4c if np.any(cache.ball_v4c[:, 2] > 0) else None,
        ball_grid=cache.ball_grid if np.any(cache.ball_grid[:, 2] > 0) else None,
        ball_ravel=cache.ball_ravel if np.any(cache.ball_ravel[:, 2] > 0) else None,
    )

    half_b = ball_window_frames // 2
    stride_b_to_p = max(1, ball_window_frames // max(pose_window_frames, 1))
    feature_rows: list[np.ndarray] = []

    for contact in contacts:
        idx = int(np.clip(contact.frame_index, 0, n - 1))
        b_lo = idx - half_b
        xy_slice = np.full((ball_window_frames, 2), np.nan, dtype=np.float32)
        tid_slice = np.full(ball_window_frames, -1, dtype=np.int32)
        for k in range(ball_window_frames):
            j = b_lo + k
            if 0 <= j < n:
                xy_slice[k] = xy_norm[j]
                tid_slice[k] = track_id[j]

        pb_slice = np.zeros((pose_window_frames, cache.pose_boxes.shape[1], 5), dtype=np.float32)
        pk_slice = np.zeros((pose_window_frames, cache.pose_kpts.shape[1], 17, 3), dtype=np.float32)
        for fi in range(pose_window_frames):
            bj = b_lo + fi * stride_b_to_p + 1
            pj = int(np.clip(bj // max(cache.pose_stride, 1), 0, len(cache.pose_boxes) - 1))
            pb_slice[fi] = cache.pose_boxes[pj]
            pk_slice[fi] = cache.pose_kpts[pj]

        feat = extract_contact_features(
            xy_slice,
            tid_slice,
            pb_slice,
            pk_slice,
            video_width=cache.video_width,
            video_height=cache.video_height,
            calibration=calibration,
            team_side=contact.team_side,
            fps_ball=cache.eff_fps,
            anchor_ball_index=half_b,
        )
        feature_rows.append(feat)

    probs = bundle.predict_proba(np.stack(feature_rows, axis=0))
    if visual_probs is not None:
        v_arr = np.asarray(visual_probs, dtype=np.float32)
        if v_arr.shape != probs.shape:
            raise ValueError(f"visual_probs shape {v_arr.shape} does not match classifier probs {probs.shape}")
        w = float(np.clip(visual_weight, 0.0, 1.0))
        probs = w * v_arr + (1.0 - w) * probs

    if use_viterbi:
        cls_indices = viterbi_decode_contact_sequence(
            probs,
            [c.timestamp_seconds for c in contacts],
            [c.player_court_xy for c in contacts],
            class_labels=bundle.labels,
            config=viterbi_config,
        )
    else:
        cls_indices = [int(np.argmax(probs[i])) for i in range(len(contacts))]

    raw_events: list[ActionEvent] = []
    for idx_c, (contact, cls_idx) in enumerate(zip(contacts, cls_indices, strict=True)):
        action_label = bundle.labels[cls_idx]
        if action_label == "background":
            continue
        start_s = max(0.0, contact.timestamp_seconds - event_half_window_seconds)
        end_s = contact.timestamp_seconds + event_half_window_seconds
        raw_events.append(
            ActionEvent(
                video_id=video_id,
                event_id=f"contact-{idx_c + 1:04d}",
                start_ms=seconds_to_milliseconds(start_s),
                end_ms=seconds_to_milliseconds(end_s),
                action=action_label,
                confidence=float(probs[idx_c, cls_idx]),
                team_side=contact.team_side,
                player_number=None,
                status="predicted",
                model_version=model_version,
                source="ball_pose_court",
            )
        )

    if not apply_state_machine:
        return raw_events, None
    sm_result = apply_rally_state_machine(raw_events, config=state_machine_config)
    return list(sm_result.events), sm_result
