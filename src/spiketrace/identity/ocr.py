"""Pluggable jersey-number OCR adapters (RapidDet+PARSeq hybrid and RapidOCR)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class FrameOcrPrediction:
    """Single-frame jersey OCR result produced by a recognizer backend."""

    number: str | None
    confidence: float
    raw_text: str
    source: str = "detector"  # detector | band_fallback | none


class JerseyNumberRecognizer(Protocol):
    """Pluggable recognizer contract mapping a torso crop to a jersey number."""

    @property
    def model_version(self) -> str: ...

    def recognize(self, torso_bgr: np.ndarray, *, view_hint: str = "back") -> FrameOcrPrediction: ...


def extract_jersey_digits(raw_text: str) -> str | None:
    """Extract a valid 1-2 digit jersey number while rejecting names/letters."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    if re.search(r"[A-Za-z]", cleaned):
        return None
    digits = "".join(re.findall(r"\d", cleaned))
    if not digits or not (1 <= len(digits) <= 2):
        return None
    if digits == "0":
        return None
    return digits


def crop_number_band(torso_bgr: np.ndarray, view_hint: str = "back") -> np.ndarray:
    """Crop the vertical band where jersey numbers sit below surnames/team names."""
    if torso_bgr.size == 0 or min(torso_bgr.shape[:2]) < 8:
        return torso_bgr
    h, w = torso_bgr.shape[:2]
    if view_hint == "back":
        y1, y2 = round(h * 0.22), round(h * 0.86)
    else:
        y1, y2 = round(h * 0.14), round(h * 0.82)
    x1, x2 = round(w * 0.08), round(w * 0.92)
    band = torso_bgr[y1:y2, x1:x2]
    return band if band.size > 0 and min(band.shape[:2]) >= 8 else torso_bgr


def prepare_torso_for_detector(
    torso_bgr: np.ndarray,
    *,
    target_height: int = 180,
    border_px: int = 16,
) -> np.ndarray:
    """Upscale small torso crops and pad borders so text detectors catch edge digits."""
    import cv2

    h, w = torso_bgr.shape[:2]
    if h < target_height:
        scale = target_height / max(h, 1)
        resized = cv2.resize(
            torso_bgr,
            (max(16, round(w * scale)), target_height),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        resized = torso_bgr
    if border_px <= 0:
        return resized
    return cv2.copyMakeBorder(
        resized,
        border_px,
        border_px,
        border_px,
        border_px,
        cv2.BORDER_REPLICATE,
    )


class RapidOcrRecognizer:
    """Lightweight ONNX-only RapidOCR backend (no PyTorch OCR weights needed)."""

    def __init__(self, *, target_height: int = 180) -> None:
        self.target_height = target_height
        self._rapid: Any = None

    @property
    def model_version(self) -> str:
        return "rapidocr-onnxruntime"

    def _ensure_loaded(self) -> Any:
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
        return self._rapid

    def recognize(self, torso_bgr: np.ndarray, *, view_hint: str = "back") -> FrameOcrPrediction:
        rapid = self._ensure_loaded()
        prepped = prepare_torso_for_detector(torso_bgr, target_height=self.target_height)
        result, _ = rapid(prepped)
        best = FrameOcrPrediction(None, 0.0, "", "none")
        if not result:
            return best
        for item in result:
            raw_text = str(item[1])
            score = max(0.0, min(1.0, float(item[2])))
            digits = extract_jersey_digits(raw_text)
            if digits is not None and score > best.confidence:
                best = FrameOcrPrediction(digits, score, raw_text, "detector")
        return best


class RapidDetParseqRecognizer:
    """Hybrid backend: RapidOCR DBNet text box localization + PARSeq recognition.

    DBNet localizes jersey number boxes (ignoring surnames/team names), and
    PARSeq recognizes curved/blurred sports digits. Falls back to the center
    number band with a confidence penalty when DBNet misses small far-court digits.
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        target_height: int = 180,
        fallback_weight: float = 0.85,
        enable_band_fallback: bool = True,
    ) -> None:
        self.device = device
        self.target_height = target_height
        self.fallback_weight = fallback_weight
        self.enable_band_fallback = enable_band_fallback
        self._rapid: Any = None
        self._parseq: Any = None
        self._parseq_tf: Any = None

    @property
    def model_version(self) -> str:
        return "rapiddet+parseq-v1"

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
        if self._parseq is None:
            import torch
            from torchvision import transforms

            resolved_device = self.device
            if resolved_device == "cuda" and not torch.cuda.is_available():
                resolved_device = "cpu"
            self.device = resolved_device
            self._parseq = (
                torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True)
                .eval()
                .to(resolved_device)
            )
            img_size = self._parseq.hparams.img_size
            self._parseq_tf = transforms.Compose(
                [
                    transforms.Resize(img_size, transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(0.5, 0.5),
                ]
            )
        return self._rapid, self._parseq, self._parseq_tf

    def _recognize_parseq_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        import cv2
        import torch
        from PIL import Image

        _, parseq, tf = self._ensure_loaded()
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = parseq(tensor)
            probs = logits.softmax(-1)
            labels, confs = parseq.tokenizer.decode(probs)
        text = str(labels[0])
        token_probs = confs[0].detach().cpu().numpy()
        if len(token_probs) > 1:
            conf = float(np.prod(token_probs[:-1]) ** (1.0 / len(token_probs[:-1])))
        elif len(token_probs) == 1:
            conf = float(token_probs[0])
        else:
            conf = 0.0
        return text, max(0.0, min(1.0, conf))

    def recognize(self, torso_bgr: np.ndarray, *, view_hint: str = "back") -> FrameOcrPrediction:
        rapid, _, _ = self._ensure_loaded()
        prepped = prepare_torso_for_detector(torso_bgr, target_height=self.target_height)
        result, _ = rapid(prepped)
        best = FrameOcrPrediction(None, 0.0, "", "none")
        ph, pw = prepped.shape[:2]

        if result:
            for item in result:
                pts = np.asarray(item[0], dtype=np.float32)
                xs, ys = pts[:, 0], pts[:, 1]
                bx1 = max(0, math.floor(float(xs.min())) - 4)
                by1 = max(0, math.floor(float(ys.min())) - 4)
                bx2 = min(pw, math.ceil(float(xs.max())) + 4)
                by2 = min(ph, math.ceil(float(ys.max())) + 4)
                if bx2 - bx1 < 6 or by2 - by1 < 6:
                    continue
                sub = prepped[by1:by2, bx1:bx2]
                raw_text, score = self._recognize_parseq_crop(sub)
                digits = extract_jersey_digits(raw_text)
                if digits is not None and score > best.confidence:
                    best = FrameOcrPrediction(digits, score, raw_text, "detector")

        if best.number is None and self.enable_band_fallback:
            band = crop_number_band(torso_bgr, view_hint=view_hint)
            raw_text, score = self._recognize_parseq_crop(band)
            digits = extract_jersey_digits(raw_text)
            if digits is not None:
                penalized = max(0.0, min(1.0, score * self.fallback_weight))
                best = FrameOcrPrediction(digits, penalized, raw_text, "band_fallback")

        return best


def build_number_recognizer(
    backend: str = "rapiddet_parseq",
    *,
    device: str = "cuda",
) -> JerseyNumberRecognizer:
    """Factory for pluggable jersey OCR backends."""
    if backend == "rapiddet_parseq":
        return RapidDetParseqRecognizer(device=device)
    if backend == "rapidocr":
        return RapidOcrRecognizer()
    raise ValueError(f"Unsupported OCR backend: {backend!r}")
