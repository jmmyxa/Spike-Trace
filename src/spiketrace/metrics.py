from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .constants import ACTION_LABELS, BACKGROUND_LABEL
from .errors import SpikeTraceError


def classification_metrics(
    targets: Sequence[int], predictions: Sequence[int], labels: Sequence[str]
) -> dict[str, object]:
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have the same length.")
    if not labels:
        raise ValueError("labels cannot be empty.")

    size = len(labels)
    confusion = [[0 for _ in range(size)] for _ in range(size)]
    for target, prediction in zip(targets, predictions):
        if not 0 <= target < size or not 0 <= prediction < size:
            raise ValueError("Class index is outside the label range.")
        confusion[target][prediction] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    correct = 0
    for index, label in enumerate(labels):
        true_positive = confusion[index][index]
        false_positive = (
            sum(confusion[row][index] for row in range(size)) - true_positive
        )
        false_negative = sum(confusion[index]) - true_positive
        support = sum(confusion[index])
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = true_positive / (true_positive + false_negative) if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        per_class[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        f1_values.append(f1)
        correct += true_positive

    total = len(targets)
    return {
        "accuracy": round(correct / total, 6) if total else 0.0,
        "macro_f1": round(sum(f1_values) / len(f1_values), 6),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "values": confusion,
        },
        "samples": total,
    }


def temporal_iou(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> float:
    """Compute 1D temporal Intersection-over-Union for two [start, end] intervals."""
    values = (start_a, end_a, start_b, end_b)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values
    ):
        raise ValueError("Interval bounds must be finite numbers.")
    a0, a1, b0, b1 = (float(value) for value in values)
    if a1 < a0 or b1 < b0:
        raise ValueError("Interval end cannot be earlier than start.")
    intersection = max(0.0, min(a1, b1) - max(a0, b0))
    if intersection <= 0.0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _coerce_timed_event(item: Any) -> tuple[str, float, float]:
    if isinstance(item, Mapping):
        raw_action = item.get("action", item.get("label"))
        if not isinstance(raw_action, str) or not raw_action.strip():
            raise ValueError("Event mapping must provide a non-empty action/label.")
        if "start_seconds" in item and "end_seconds" in item:
            start = float(item["start_seconds"])
            end = float(item["end_seconds"])
        elif "start_ms" in item and "end_ms" in item:
            start = float(item["start_ms"]) / 1000.0
            end = float(item["end_ms"]) / 1000.0
        else:
            raise ValueError(
                "Event mapping must provide start_seconds/end_seconds or start_ms/end_ms."
            )
        return raw_action.strip(), start, end

    action = getattr(item, "action", getattr(item, "label", None))
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Event object must provide a non-empty action or label.")
    if hasattr(item, "start_seconds") and hasattr(item, "end_seconds"):
        start = float(item.start_seconds)
        end = float(item.end_seconds)
    elif hasattr(item, "start_ms") and hasattr(item, "end_ms"):
        start = float(item.start_ms) / 1000.0
        end = float(item.end_ms) / 1000.0
    else:
        raise ValueError(
            "Event object must provide start_seconds/end_seconds or start_ms/end_ms."
        )
    return action.strip(), start, end


def event_level_metrics(
    truth_events: Sequence[Any],
    predicted_events: Sequence[Any],
    *,
    labels: Sequence[str] | None = None,
    tiou_threshold: float = 0.5,
    background_label: str = BACKGROUND_LABEL,
) -> dict[str, object]:
    """Evaluate ActionEvent predictions against ground truth via tIoU and count errors."""
    if (
        isinstance(tiou_threshold, bool)
        or not isinstance(tiou_threshold, (int, float))
        or not math.isfinite(float(tiou_threshold))
        or not 0.0 < float(tiou_threshold) <= 1.0
    ):
        raise ValueError("tiou_threshold must be in (0, 1].")
    threshold = float(tiou_threshold)

    truth_parsed = [
        event
        for event in (_coerce_timed_event(item) for item in truth_events)
        if event[0] != background_label
    ]
    pred_parsed = [
        event
        for event in (_coerce_timed_event(item) for item in predicted_events)
        if event[0] != background_label
    ]

    if labels is None:
        base = [label for label in ACTION_LABELS if label != background_label]
        extras = sorted(
            {
                action
                for action, _, _ in (*truth_parsed, *pred_parsed)
                if action not in base
            }
        )
        active_labels = [*base, *extras]
    else:
        active_labels = [label for label in labels if label != background_label]
        if not active_labels:
            raise ValueError("At least one non-background label is required.")

    per_class: dict[str, dict[str, float | int | None]] = {}
    matched_tious_all: list[float] = []
    f1_values: list[float] = []
    f1_present_values: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    sum_abs_count_error = 0

    for label in active_labels:
        class_truths = [item for item in truth_parsed if item[0] == label]
        class_preds = [item for item in pred_parsed if item[0] == label]

        candidates: list[tuple[float, float, int, int]] = []
        for pred_idx, (_, p_start, p_end) in enumerate(class_preds):
            p_center = (p_start + p_end) / 2.0
            for truth_idx, (_, t_start, t_end) in enumerate(class_truths):
                iou = temporal_iou(p_start, p_end, t_start, t_end)
                if iou >= threshold:
                    t_center = (t_start + t_end) / 2.0
                    candidates.append(
                        (-iou, abs(p_center - t_center), pred_idx, truth_idx)
                    )
        candidates.sort()

        used_preds: set[int] = set()
        used_truths: set[int] = set()
        matched_tious: list[float] = []
        for neg_iou, _, pred_idx, truth_idx in candidates:
            if pred_idx in used_preds or truth_idx in used_truths:
                continue
            used_preds.add(pred_idx)
            used_truths.add(truth_idx)
            matched_tious.append(-neg_iou)

        tp = len(matched_tious)
        fp = len(class_preds) - tp
        fn = len(class_truths) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        mean_tiou = sum(matched_tious) / tp if tp else 0.0

        true_count = len(class_truths)
        predicted_count = len(class_preds)
        signed_count_error = predicted_count - true_count
        abs_count_error = abs(signed_count_error)
        relative_count_error: float | None
        if true_count > 0:
            relative_count_error = round(abs_count_error / true_count, 6)
        elif predicted_count == 0:
            relative_count_error = 0.0
        else:
            relative_count_error = None

        per_class[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "mean_tiou": round(mean_tiou, 6),
            "true_count": true_count,
            "predicted_count": predicted_count,
            "signed_count_error": signed_count_error,
            "abs_count_error": abs_count_error,
            "relative_count_error": relative_count_error,
        }
        matched_tious_all.extend(matched_tious)
        f1_values.append(f1)
        if true_count > 0:
            f1_present_values.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        sum_abs_count_error += abs_count_error

    micro_precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    )
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall)
        else 0.0
    )
    true_total = sum(int(item["true_count"]) for item in per_class.values())
    predicted_total = sum(int(item["predicted_count"]) for item in per_class.values())
    signed_total_error = predicted_total - true_total

    return {
        "tiou_threshold": threshold,
        "labels": active_labels,
        "macro_f1": round(sum(f1_values) / len(f1_values), 6) if f1_values else 0.0,
        "macro_f1_present": (
            round(sum(f1_present_values) / len(f1_present_values), 6)
            if f1_present_values
            else 0.0
        ),
        "micro_precision": round(micro_precision, 6),
        "micro_recall": round(micro_recall, 6),
        "micro_f1": round(micro_f1, 6),
        "mean_tiou": (
            round(sum(matched_tious_all) / len(matched_tious_all), 6)
            if matched_tious_all
            else 0.0
        ),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_count_error": {
            "true_total": true_total,
            "predicted_total": predicted_total,
            "signed_error": signed_total_error,
            "abs_error": abs(signed_total_error),
            "sum_per_class_abs_error": sum_abs_count_error,
            "mean_per_class_abs_error": (
                round(sum_abs_count_error / len(active_labels), 6)
                if active_labels
                else 0.0
            ),
        },
        "per_class": per_class,
    }


def evaluate_events_against_manifest(
    events_json_path: str | Path,
    manifest_path: str | Path,
    *,
    tiou_threshold: float = 0.5,
    video_root: str | Path | None = None,
    require_files: bool = True,
    split: str | None = None,
    output_json: str | Path | None = None,
) -> dict[str, object]:
    """Load events.json and a ground-truth manifest CSV and compute event-level tIoU metrics."""
    from .manifest import load_manifest

    events_path = Path(events_json_path).expanduser().resolve()
    payload = json.loads(events_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise SpikeTraceError("events_json must contain an object with an 'events' list.")

    records = load_manifest(
        manifest_path, video_root=video_root, require_files=require_files
    )
    if split is not None:
        records = [record for record in records if record.split == split]

    report = {
        "events_json": str(events_path),
        "manifest": str(Path(manifest_path).expanduser().resolve()),
        "split": split,
        "metrics": event_level_metrics(
            records, payload["events"], tiou_threshold=tiou_threshold
        ),
    }
    if output_json is not None:
        destination = Path(output_json).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report["output_json"] = str(destination)
    return report
