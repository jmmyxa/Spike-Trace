"""Tight player-centered video action classifier (R3D-18) for contact-anchored recognition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .contact_classifier import CONTACT_ACTION_LABELS
from .contacts import BallContact
from .ml import resolve_device

PLAYER_CROP_FORMAT_VERSION = 1
KINETICS_MEAN: tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
KINETICS_STD: tuple[float, float, float] = (0.22803, 0.22145, 0.216989)


def make_player_crop_box(
    player_bbox_xyxy: Sequence[float],
    video_width: int,
    video_height: int,
    *,
    scale: float = 2.2,
    upward_bias: float = 0.18,
    min_side_px: float = 160.0,
    max_frame_fraction: float = 0.85,
) -> tuple[int, int, int, int]:
    """Build a square crop centered tightly on the acting player with upward headroom for arms/ball."""
    if video_width <= 0 or video_height <= 0:
        raise ValueError("video_width and video_height must be positive")
    x1, y1, x2, y2 = (float(player_bbox_xyxy[i]) for i in range(4))
    ph = max(y2 - y1, 60.0)
    pw = max(x2 - x1, 35.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) - upward_bias * ph
    side = max(ph * scale, pw * scale, min_side_px)
    side = min(side, min(video_width, video_height) * max_frame_fraction)
    half = side * 0.5
    cx1 = round(float(np.clip(cx - half, 0.0, max(0.0, video_width - side))))
    cy1 = round(float(np.clip(cy - half, 0.0, max(0.0, video_height - side))))
    cx2 = round(min(float(video_width), cx1 + side))
    cy2 = round(min(float(video_height), cy1 + side))
    return (max(0, cx1), max(0, cy1), max(cx1 + 1, cx2), max(cy1 + 1, cy2))


def extract_player_crop_clips(
    video_path: str | Path,
    contacts: Sequence[BallContact],
    *,
    num_frames: int = 16,
    span_seconds: float = 0.90,
    image_size: int = 112,
    crop_scale: float = 2.2,
    upward_bias: float = 0.18,
) -> np.ndarray:
    """Decode tight player-centered RGB clips ``(N, T, H, W, 3)`` uint8 for a sequence of contacts."""
    import cv2

    n = len(contacts)
    clips = np.zeros((n, num_frames, image_size, image_size, 3), dtype=np.uint8)
    if n == 0:
        return clips

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        order = sorted(range(n), key=lambda idx: contacts[idx].timestamp_seconds)
        for idx in order:
            contact = contacts[idx]
            cx1, cy1, cx2, cy2 = make_player_crop_box(
                contact.player_bbox_xyxy,
                width,
                height,
                scale=crop_scale,
                upward_bias=upward_bias,
            )
            f_start = max(0, round((contact.timestamp_seconds - 0.5 * span_seconds) * fps))
            f_end = min(
                max(0, total_frames - 1),
                round((contact.timestamp_seconds + 0.5 * span_seconds) * fps),
            )
            if f_end <= f_start:
                f_end = min(max(0, total_frames - 1), f_start + num_frames)
            target_idxs = np.linspace(f_start, f_end, num_frames).round().astype(int)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idxs[0]))
            cur = int(target_idxs[0])
            ptr = 0
            last_rgb: np.ndarray | None = None
            while ptr < num_frames and cur <= int(target_idxs[-1]) + 2:
                ok, frame = cap.read()
                if not ok:
                    break
                while ptr < num_frames and int(target_idxs[ptr]) == cur:
                    sub = frame[cy1:cy2, cx1:cx2]
                    if sub.size == 0:
                        sub = frame
                    resized = cv2.resize(sub, (image_size, image_size), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    clips[idx, ptr] = rgb
                    last_rgb = rgb
                    ptr += 1
                cur += 1
            while ptr < num_frames and last_rgb is not None:
                clips[idx, ptr] = last_rgb
                ptr += 1
    finally:
        cap.release()
    return clips


def build_player_crop_model(
    num_classes: int,
    *,
    pretrained: bool = True,
    freeze_early_layers: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    """Create an R3D-18 player-crop classifier with early motion filters optionally frozen."""
    from torchvision.models.video import R3D_18_Weights, r3d_18

    weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r3d_18(weights=weights)
    if freeze_early_layers:
        for name, param in model.named_parameters():
            if name.startswith(("stem", "layer1", "layer2")):
                param.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def augment_player_crop_batch(clips: torch.Tensor) -> torch.Tensor:
    """Apply domain-erasing augmentations (hflip, random grayscale, lighting, temporal shift)."""
    if clips.ndim != 5 or clips.shape[1] != 3:
        raise ValueError("clips must have shape (B, 3, T, H, W)")
    batch_size = clips.shape[0]
    out = clips.clone()
    flip = torch.rand(batch_size, device=clips.device) < 0.5
    out[flip] = torch.flip(out[flip], dims=[4])

    gray_mask = torch.rand(batch_size, device=clips.device) < 0.35
    if bool(gray_mask.any()):
        gray = out[gray_mask].mean(dim=1, keepdim=True).expand(-1, 3, -1, -1, -1)
        out[gray_mask] = gray

    bright = 0.75 + 0.5 * torch.rand(batch_size, 1, 1, 1, 1, device=clips.device)
    contrast = 0.75 + 0.5 * torch.rand(batch_size, 1, 1, 1, 1, device=clips.device)
    mean_v = out.mean(dim=(2, 3, 4), keepdim=True)
    out = ((out - mean_v) * contrast + mean_v) * bright

    for b_idx in range(batch_size):
        shift = int(torch.randint(-2, 3, (1,)).item())
        if shift > 0:
            out[b_idx, :, shift:] = out[b_idx, :, :-shift].clone()
        elif shift < 0:
            out[b_idx, :, :shift] = out[b_idx, :, -shift:].clone()
    return out.clamp(0.0, 1.0)


@dataclass(frozen=True)
class PlayerCropClassifierBundle:
    """Serializable multi-seed ensemble of tight player-crop R3D-18 classifiers."""

    labels: tuple[str, ...]
    num_frames: int
    image_size: int
    dropout: float
    freeze_early_layers: bool
    state_dicts: tuple[dict[str, torch.Tensor], ...]


def _clips_to_float_tensor(clips_uint8: np.ndarray) -> torch.Tensor:
    arr = np.asarray(clips_uint8)
    if arr.ndim != 5 or arr.shape[-1] != 3:
        raise ValueError("clips_uint8 must have shape (N, T, H, W, 3)")
    return torch.from_numpy(arr).permute(0, 4, 1, 2, 3).float() / 255.0


def _normalize_kinetics(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(KINETICS_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def train_player_crop_classifier(
    clips_uint8: np.ndarray,
    labels: Sequence[str],
    *,
    class_labels: Sequence[str] = CONTACT_ACTION_LABELS,
    num_seeds: int = 3,
    epochs: int = 22,
    batch_size: int = 16,
    lr: float = 2e-4,
    weight_decay: float = 3e-2,
    dropout: float = 0.5,
    freeze_early_layers: bool = True,
    pretrained: bool = True,
    device: str = "auto",
) -> PlayerCropClassifierBundle:
    """Train a domain-augmented multi-seed ensemble of player-crop R3D-18 models."""
    x_cpu = _clips_to_float_tensor(clips_uint8)
    if len(x_cpu) == 0 or len(x_cpu) != len(labels):
        raise ValueError("clips_uint8 and labels must be non-empty and share the same length")
    label_tuple = tuple(class_labels)
    label_to_idx = {name: idx for idx, name in enumerate(label_tuple)}
    try:
        y_np = np.array([label_to_idx[name] for name in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unknown label {exc.args[0]!r}; expected one of {label_tuple}") from exc

    torch_device = resolve_device(device)
    y_tensor = torch.tensor(y_np, dtype=torch.long, device=torch_device)
    counts = np.bincount(y_np, minlength=len(label_tuple)).astype(np.float32)
    cw = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1.0)), dtype=torch.float32, device=torch_device)
    cw = cw / cw.mean()

    state_dicts: list[dict[str, torch.Tensor]] = []
    for seed in range(max(1, num_seeds)):
        torch.manual_seed(seed)
        model = build_player_crop_model(
            len(label_tuple),
            pretrained=pretrained,
            freeze_early_layers=freeze_early_layers,
            dropout=dropout,
        ).to(torch_device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.08)

        for _ in range(max(1, epochs)):
            model.train()
            perm = torch.randperm(len(x_cpu))
            for start in range(0, len(perm), max(1, batch_size)):
                idx = perm[start : start + batch_size]
                xb = _normalize_kinetics(augment_player_crop_batch(x_cpu[idx].to(torch_device)))
                yb = y_tensor[idx]
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        state_dicts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    return PlayerCropClassifierBundle(
        labels=label_tuple,
        num_frames=int(clips_uint8.shape[1]),
        image_size=int(clips_uint8.shape[2]),
        dropout=float(dropout),
        freeze_early_layers=bool(freeze_early_layers),
        state_dicts=tuple(state_dicts),
    )


def predict_player_crop_proba(
    bundle: PlayerCropClassifierBundle,
    clips_uint8: np.ndarray,
    *,
    batch_size: int = 16,
    device: str = "auto",
    use_hflip_tta: bool = True,
) -> np.ndarray:
    """Predict ``(N, C)`` class probabilities for tight player-crop RGB clips."""
    if len(clips_uint8) == 0:
        return np.zeros((0, len(bundle.labels)), dtype=np.float32)
    x_cpu = _clips_to_float_tensor(clips_uint8)
    torch_device = resolve_device(device)
    probs_sum = np.zeros((len(x_cpu), len(bundle.labels)), dtype=np.float32)

    for state in bundle.state_dicts:
        model = build_player_crop_model(
            len(bundle.labels),
            pretrained=False,
            freeze_early_layers=bundle.freeze_early_layers,
            dropout=bundle.dropout,
        )
        model.load_state_dict(state)
        model.to(torch_device)
        model.eval()
        batch_probs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_cpu), max(1, batch_size)):
                xb = x_cpu[start : start + batch_size].to(torch_device)
                p1 = torch.softmax(model(_normalize_kinetics(xb)), dim=-1)
                if use_hflip_tta:
                    p2 = torch.softmax(model(_normalize_kinetics(torch.flip(xb, dims=[4]))), dim=-1)
                    p = 0.5 * (p1 + p2)
                else:
                    p = p1
                batch_probs.append(p.cpu().numpy())
        probs_sum += np.concatenate(batch_probs, axis=0)

    return probs_sum / max(len(bundle.state_dicts), 1)


def save_player_crop_classifier(bundle: PlayerCropClassifierBundle, output_path: str | Path) -> Path:
    """Persist a ``PlayerCropClassifierBundle`` checkpoint via ``torch.save``."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": PLAYER_CROP_FORMAT_VERSION,
        "labels": list(bundle.labels),
        "num_frames": bundle.num_frames,
        "image_size": bundle.image_size,
        "dropout": bundle.dropout,
        "freeze_early_layers": bundle.freeze_early_layers,
        "state_dicts": list(bundle.state_dicts),
    }
    torch.save(payload, dst)
    return dst


def load_player_crop_classifier(checkpoint_path: str | Path) -> PlayerCropClassifierBundle:
    """Load a ``PlayerCropClassifierBundle`` saved by ``save_player_crop_classifier``."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dicts" not in payload:
        raise ValueError("Invalid player-crop classifier checkpoint")
    return PlayerCropClassifierBundle(
        labels=tuple(str(x) for x in payload["labels"]),
        num_frames=int(payload["num_frames"]),
        image_size=int(payload["image_size"]),
        dropout=float(payload["dropout"]),
        freeze_early_layers=bool(payload.get("freeze_early_layers", True)),
        state_dicts=tuple(payload["state_dicts"]),
    )
