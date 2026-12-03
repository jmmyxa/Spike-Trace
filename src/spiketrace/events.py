from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal

from .constants import BACKGROUND_LABEL, UNDERHAND_PASS_LABEL
from .domain import ActionEvent, ActionWindow


@dataclass(frozen=True, slots=True)
class RallyStateMachineConfig:
    rally_gap_seconds: float = 5.0
    possession_gap_seconds: float = 2.5
    auto_accept_confidence: float = 0.80
    min_serve_gap_seconds: float = 4.0
    min_attack_to_serve_seconds: float = 1.5
    max_non_block_touches_per_possession: int = 3
    reclassify_seven_class_underhand: bool = True

    def __post_init__(self) -> None:
        for name in (
            "rally_gap_seconds",
            "possession_gap_seconds",
            "auto_accept_confidence",
            "min_serve_gap_seconds",
            "min_attack_to_serve_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number.")
        if self.rally_gap_seconds <= 0 or self.possession_gap_seconds <= 0:
            raise ValueError("rally_gap_seconds and possession_gap_seconds must be positive.")
        if self.possession_gap_seconds > self.rally_gap_seconds:
            raise ValueError("possession_gap_seconds cannot exceed rally_gap_seconds.")
        if not 0 <= self.auto_accept_confidence <= 1:
            raise ValueError("auto_accept_confidence must be between 0 and 1.")
        if self.min_serve_gap_seconds < 0 or self.min_attack_to_serve_seconds < 0:
            raise ValueError("Minimum transition gaps cannot be negative.")
        if (
            isinstance(self.max_non_block_touches_per_possession, bool)
            or not isinstance(self.max_non_block_touches_per_possession, int)
            or self.max_non_block_touches_per_possession <= 0
        ):
            raise ValueError("max_non_block_touches_per_possession must be a positive integer.")


@dataclass(frozen=True, slots=True)
class RallyStateMachineResult:
    events: list[ActionEvent]
    event_metadata: dict[str, dict[str, object]]
    summary: dict[str, int | float]


def apply_rally_state_machine(
    events: Sequence[ActionEvent],
    *,
    config: RallyStateMachineConfig | None = None,
) -> RallyStateMachineResult:
    """Resolve visual underhand_pass events into receive/dig and triage events.

    Single-half-court invariants:
    - Our side's ``serve`` belongs to us; any subsequent ``underhand_pass`` in the
      same rally is ``dig``, never ``receive``.
    - A ``receive`` can only occur as our side's first touch of a new rally
      (after a dead-ball gap >= ``rally_gap_seconds`` and before any prior action
      by our side in that rally).
    - Events with high confidence and no volleyball grammar violations are marked
      ``auto_accepted``; low-confidence or conflicting events are marked
      ``needs_review`` with explicit ``review_reasons``.
    """
    cfg = config or RallyStateMachineConfig()
    ordered = sorted(events, key=lambda item: (item.start_ms, item.end_ms, item.event_id))

    resolved_events: list[ActionEvent] = []
    event_metadata: dict[str, dict[str, object]] = {}

    rally_index = 0
    rally_event_count = 0
    rally_has_our_serve = False
    rally_has_receive = False
    possession_non_block_touches = 0
    prev_event: ActionEvent | None = None

    auto_accepted_count = 0
    needs_review_count = 0
    reclassified_count = 0
    conflict_count = 0

    for event in ordered:
        gap_seconds = (
            (event.start_ms - prev_event.end_ms) / 1000.0
            if prev_event is not None
            else None
        )
        if prev_event is None or (gap_seconds is not None and gap_seconds >= cfg.rally_gap_seconds):
            rally_index += 1
            rally_event_count = 0
            rally_has_our_serve = False
            rally_has_receive = False
            possession_non_block_touches = 0
            in_same_possession = False
        elif gap_seconds is not None and gap_seconds >= cfg.possession_gap_seconds:
            possession_non_block_touches = 0
            in_same_possession = False
        else:
            in_same_possession = True

        raw_action = event.action
        resolved_action = raw_action
        review_reasons: list[str] = []

        if raw_action == UNDERHAND_PASS_LABEL:
            if rally_event_count == 0 and not rally_has_our_serve and not rally_has_receive:
                resolved_action = "receive"
            else:
                resolved_action = "dig"
        elif raw_action == "receive" and (
            rally_event_count > 0 or rally_has_our_serve or rally_has_receive
        ):
            if cfg.reclassify_seven_class_underhand:
                resolved_action = "dig"
                review_reasons.append("reclassified_receive_to_dig_mid_rally")
            else:
                review_reasons.append("invalid_receive_mid_rally")

        if event.confidence < cfg.auto_accept_confidence:
            review_reasons.append("low_confidence")

        if resolved_action == "serve":
            if (
                prev_event is not None
                and prev_event.action == "attack"
                and gap_seconds is not None
                and gap_seconds < cfg.min_attack_to_serve_seconds
            ):
                review_reasons.append("invalid_transition_attack_to_serve")
            if (
                rally_has_our_serve
                and gap_seconds is not None
                and gap_seconds < cfg.min_serve_gap_seconds
            ):
                review_reasons.append("duplicate_serve_in_rally")
            elif rally_event_count > 0 and "invalid_transition_attack_to_serve" not in review_reasons:
                review_reasons.append("unexpected_serve_mid_rally")

        if (
            in_same_possession
            and prev_event is not None
            and resolved_action == prev_event.action
            and resolved_action != "block"
        ):
            review_reasons.append(f"repeated_{resolved_action}_in_possession")

        touch_index = 0
        if resolved_action != "block":
            possession_non_block_touches += 1
            touch_index = possession_non_block_touches
            if possession_non_block_touches > cfg.max_non_block_touches_per_possession:
                review_reasons.append("excess_touches_in_possession")

        status = "auto_accepted" if not review_reasons else "needs_review"
        updated = replace(event, action=resolved_action, status=status)
        resolved_events.append(updated)

        reclassified = resolved_action != raw_action
        has_conflict = any(reason != "low_confidence" for reason in review_reasons)
        if status == "auto_accepted":
            auto_accepted_count += 1
        else:
            needs_review_count += 1
        if reclassified:
            reclassified_count += 1
        if has_conflict:
            conflict_count += 1

        event_metadata[updated.event_id] = {
            "rally_index": rally_index,
            "possession_touch_index": touch_index,
            "raw_action": raw_action,
            "reclassified": reclassified,
            "review_reasons": review_reasons,
        }

        rally_event_count += 1
        if resolved_action == "serve":
            rally_has_our_serve = True
        elif resolved_action == "receive":
            rally_has_receive = True
        prev_event = updated

    total = len(resolved_events)
    summary: dict[str, int | float] = {
        "total_events": total,
        "auto_accepted_count": auto_accepted_count,
        "needs_review_count": needs_review_count,
        "auto_accept_rate": round(auto_accepted_count / total, 6) if total else 0.0,
        "reclassified_count": reclassified_count,
        "conflict_count": conflict_count,
    }
    return RallyStateMachineResult(
        events=resolved_events,
        event_metadata=event_metadata,
        summary=summary,
    )


@dataclass(slots=True)
class _EventCandidate:
    start_seconds: float
    end_seconds: float
    action: str
    confidences: list[float]
    window_indices: list[int]


def seconds_to_milliseconds(seconds: float) -> int:
    """Convert seconds to integer milliseconds using explicit half-up rounding."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise TypeError("seconds must be numeric.")
    try:
        if not math.isfinite(seconds):
            raise ValueError("seconds must be finite.")
    except OverflowError as exc:
        raise ValueError("seconds must be finite.") from exc
    return int(
        (Decimal(str(seconds)) * Decimal(1000)).to_integral_value(
            rounding=ROUND_HALF_UP
        )
    )


def merge_action_windows(
    windows: Iterable[ActionWindow],
    *,
    video_id: str,
    model_version: str,
    confidence_threshold: float = 0.5,
    merge_gap_seconds: float = 0.25,
    min_event_seconds: float = 0.2,
    background_label: str = BACKGROUND_LABEL,
) -> list[ActionEvent]:
    events, _ = merge_action_windows_with_provenance(
        windows,
        video_id=video_id,
        model_version=model_version,
        confidence_threshold=confidence_threshold,
        merge_gap_seconds=merge_gap_seconds,
        min_event_seconds=min_event_seconds,
        background_label=background_label,
    )
    return events


def merge_action_windows_with_provenance(
    windows: Iterable[ActionWindow],
    *,
    video_id: str,
    model_version: str,
    confidence_threshold: float = 0.5,
    merge_gap_seconds: float = 0.25,
    min_event_seconds: float = 0.2,
    background_label: str = BACKGROUND_LABEL,
) -> tuple[list[ActionEvent], dict[str, list[int]]]:
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    if merge_gap_seconds < 0 or min_event_seconds < 0:
        raise ValueError("Event durations and gaps cannot be negative.")

    indexed_windows = list(enumerate(windows))
    filtered = sorted(
        (
            (window_index, window)
            for window_index, window in indexed_windows
            if window.action != background_label
            and window.confidence >= confidence_threshold
        ),
        key=lambda indexed_window: (
            indexed_window[1].start_seconds,
            indexed_window[1].end_seconds,
        ),
    )

    candidates: list[_EventCandidate] = []
    for window_index, window in filtered:
        if window.end_seconds <= window.start_seconds:
            continue
        if (
            candidates
            and candidates[-1].action == window.action
            and window.start_seconds <= candidates[-1].end_seconds + merge_gap_seconds
        ):
            current = candidates[-1]
            current.end_seconds = max(current.end_seconds, window.end_seconds)
            current.confidences.append(window.confidence)
            current.window_indices.append(window_index)
        else:
            candidates.append(
                _EventCandidate(
                    start_seconds=window.start_seconds,
                    end_seconds=window.end_seconds,
                    action=window.action,
                    confidences=[window.confidence],
                    window_indices=[window_index],
                )
            )

    events: list[ActionEvent] = []
    provenance: dict[str, list[int]] = {}
    for candidate in candidates:
        if candidate.end_seconds - candidate.start_seconds < min_event_seconds:
            continue
        event_index = len(events) + 1
        event = ActionEvent(
            video_id=video_id,
            event_id=f"evt_{event_index:06d}",
            start_ms=seconds_to_milliseconds(candidate.start_seconds),
            end_ms=seconds_to_milliseconds(candidate.end_seconds),
            action=candidate.action,
            confidence=round(sum(candidate.confidences) / len(candidate.confidences), 6),
            team_side=None,
            player_number=None,
            status="predicted",
            model_version=model_version,
        )
        events.append(event)
        provenance[event.event_id] = sorted(set(candidate.window_indices))
    return events, provenance
