from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

import cv2

from .constants import SAMPLING_CONTRACT, UNDERHAND_PASS_LABEL
from .domain import ActionWindow
from .events import (
    RallyStateMachineConfig,
    apply_rally_state_machine,
    merge_action_windows_with_provenance,
)
from .ml import frames_to_tensor, load_checkpoint, require_torch, resolve_device
from .outputs import write_inference_outputs
from .video import (
    inspect_video,
    iter_sequential_video_clip_batches,
    iter_window_times,
)


def infer_video(
    video_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    stride_seconds: float = 0.4,
    confidence_threshold: float = 0.5,
    merge_gap_seconds: float = 0.25,
    min_event_seconds: float = 0.2,
    batch_size: int = 8,
    device: str = "auto",
    crop: tuple[int, int, int, int] | None = None,
    apply_state_machine: bool | None = None,
    auto_accept_confidence: float = 0.80,
    rally_gap_seconds: float = 5.0,
    review_queue_output: str | Path | None = None,
) -> dict[str, object]:
    torch = require_torch()
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    selected_device = resolve_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device=selected_device)
    metadata = inspect_video(video_path)
    num_frames = int(checkpoint["num_frames"])
    image_size = int(checkpoint["image_size"])
    window_seconds = float(checkpoint["window_seconds"])
    labels = list(checkpoint["labels"])
    model_version = str(checkpoint["model_version"])

    times = list(
        iter_window_times(
            metadata.duration_seconds,
            window_seconds=window_seconds,
            stride_seconds=stride_seconds,
        )
    )
    windows: list[ActionWindow] = []
    completed = 0
    for batch_times, clips in iter_sequential_video_clip_batches(
        metadata.path,
        times,
        num_frames=num_frames,
        image_size=image_size,
        batch_size=batch_size,
        crop=crop,
    ):
        tensors = [frames_to_tensor(clip) for clip in clips]
        batch = torch.stack(tensors).to(selected_device)
        with torch.no_grad():
            probabilities = torch.softmax(model(batch), dim=1).detach().cpu()
        scores, indices = probabilities.max(dim=1)
        for (start, end), score, index in zip(batch_times, scores, indices):
            windows.append(
                ActionWindow(
                    start_seconds=round(start, 6),
                    end_seconds=round(end, 6),
                    action=labels[int(index)],
                    confidence=round(float(score), 6),
                )
            )
        completed += len(batch_times)
        print(f"Processed {completed}/{len(times)} windows", flush=True)

    events, event_window_indices = merge_action_windows_with_provenance(
        windows,
        video_id=metadata.path.stem,
        model_version=model_version,
        confidence_threshold=confidence_threshold,
        merge_gap_seconds=merge_gap_seconds,
        min_event_seconds=min_event_seconds,
    )
    use_state_machine = (
        UNDERHAND_PASS_LABEL in labels
        if apply_state_machine is None
        else apply_state_machine
    )
    event_triage: dict[str, dict[str, object]] | None = None
    triage_summary: dict[str, object] | None = None
    if use_state_machine:
        sm_result = apply_rally_state_machine(
            events,
            config=RallyStateMachineConfig(
                rally_gap_seconds=rally_gap_seconds,
                auto_accept_confidence=auto_accept_confidence,
            ),
        )
        events = sm_result.events
        event_triage = sm_result.event_metadata
        triage_summary = dict(sm_result.summary)

    settings: dict[str, object] = {
        "device": selected_device,
        "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "video_sha256": _file_sha256(metadata.path),
        "opencv_version": str(cv2.__version__),
        "torch_version": str(torch.__version__),
        "torchvision_version": importlib.metadata.version("torchvision"),
        "video": metadata.to_dict(),
        "labels": labels,
        "num_frames": num_frames,
        "image_size": image_size,
        "window_seconds": window_seconds,
        "stride_seconds": stride_seconds,
        "confidence_threshold": confidence_threshold,
        "merge_gap_seconds": merge_gap_seconds,
        "min_event_seconds": min_event_seconds,
        "batch_size": batch_size,
        "crop": list(crop) if crop is not None else None,
        "sampling_contract": SAMPLING_CONTRACT,
        "state_machine_applied": use_state_machine,
    }
    if use_state_machine:
        settings["auto_accept_confidence"] = auto_accept_confidence
        settings["rally_gap_seconds"] = rally_gap_seconds

    json_path, csv_path = write_inference_outputs(
        output_dir,
        metadata=metadata,
        model_version=model_version,
        events=events,
        windows=windows,
        settings=settings,
        event_window_indices=event_window_indices,
        event_triage=event_triage,
        triage_summary=triage_summary,
    )
    result: dict[str, object] = {
        "video": metadata.to_dict(),
        "model_version": model_version,
        "window_count": len(windows),
        "event_count": len(events),
        "events_json": str(json_path),
        "events_csv": str(csv_path),
    }
    if triage_summary is not None:
        result["triage_summary"] = triage_summary
    if review_queue_output is not None:
        queue_path = Path(review_queue_output).expanduser().resolve()
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        review_items = []
        for event in events:
            if use_state_machine and event.status != "needs_review":
                continue
            item = event.to_dict()
            if event_triage is not None and event.event_id in event_triage:
                triage = event_triage[event.event_id]
                item["rally_index"] = triage["rally_index"]
                item["raw_action"] = triage["raw_action"]
                item["review_reasons"] = list(triage["review_reasons"])
            review_items.append(item)
        queue_payload = {
            "format_version": 1,
            "video": metadata.to_dict(),
            "source_events_json": str(json_path),
            "model_version": model_version,
            "triage_summary": triage_summary,
            "events": review_items,
        }
        queue_path.write_text(
            json.dumps(queue_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        result["review_queue_json"] = str(queue_path)
        result["review_queue_count"] = len(review_items)
    return result


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
