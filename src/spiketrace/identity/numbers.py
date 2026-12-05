from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable

from .models import NumberObservation, NumberResolution


def normalize_number(raw_text: str) -> str | None:
    """Return a digits-only OCR candidate, preserving leading zeroes."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    digits = "".join(re.findall(r"\d", raw_text))
    return digits or None


def _build_roster_lookup(roster: Iterable[str]) -> tuple[set[str], dict[int, str | None]]:
    """Build exact roster set and unambiguous numeric-value fallback map.

    If the roster contains ``"08"`` (and not ``"8"``), an OCR reading of ``"8"``
    can safely canonicalize to ``"08"`` while preserving the roster's leading-zero
    format. Ambiguous integer collisions (e.g. both ``"08"`` and ``"8"`` in the
    same roster) map to ``None`` and require an exact string match.
    """
    exact: set[str] = set()
    by_int: dict[int, str | None] = {}
    for item in roster:
        token = str(item).strip()
        if not token:
            continue
        exact.add(token)
        if token.isdigit():
            val = int(token)
            if val not in by_int:
                by_int[val] = token
            elif by_int[val] != token:
                by_int[val] = None
    return exact, by_int


def _canonicalize_against_roster(
    candidate: str,
    roster_exact: set[str],
    roster_by_int: dict[int, str | None],
) -> tuple[str, bool]:
    """Return ``(canonical_number, in_roster)``."""
    if candidate in roster_exact:
        return candidate, True
    if candidate.isdigit():
        mapped = roster_by_int.get(int(candidate))
        if mapped is not None:
            return mapped, True
    return candidate, False


def aggregate_number_candidates(
    observations: Iterable[NumberObservation],
    *,
    roster: Iterable[str] | None = None,
    min_confidence: float = 0.55,
    margin: float = 0.15,
    min_frame_confidence: float = 0.45,
    min_agreeing_frames: int = 1,
    single_frame_min_confidence: float = 0.85,
) -> NumberResolution:
    """Aggregate OCR across time without guessing when evidence conflicts.

    Safeguards against real-video failure modes:
    1. Low-confidence single-frame noise is filtered out via ``min_frame_confidence``
       and final confidence is bounded by the winner's mean raw frame confidence,
       so a lone weak reading (e.g. 0.09) cannot self-normalize to 1.0 confirmed.
    2. When ``roster`` is supplied, strong out-of-roster readings (such as an
       opponent jersey number) remain in the evidence denominator rather than
       being silently discarded, preventing a stray low-score roster vote from
       falsely confirming an opponent track.
    3. When ``min_agreeing_frames > 1``, a single agreeing frame can still confirm
       only if its raw confidence clears ``single_frame_min_confidence``.
    """
    if not 0 <= min_confidence <= 1 or not 0 <= margin <= 1:
        raise ValueError("min_confidence and margin must be between 0 and 1.")
    if not 0 <= min_frame_confidence <= 1 or not 0 <= single_frame_min_confidence <= 1:
        raise ValueError("frame confidence thresholds must be between 0 and 1.")
    if min_agreeing_frames < 1:
        raise ValueError("min_agreeing_frames must be at least 1.")

    roster_exact: set[str] | None = None
    roster_by_int: dict[int, str | None] = {}
    if roster is not None:
        roster_exact, roster_by_int = _build_roster_lookup(roster)

    in_roster_scores: defaultdict[str, float] = defaultdict(float)
    in_roster_counts: defaultdict[str, int] = defaultdict(int)
    out_of_roster_scores: defaultdict[str, float] = defaultdict(float)
    saw_visible_digits = False

    for observation in observations:
        if observation.visibility_state in {"occluded", "not_visible"}:
            continue
        candidate = normalize_number(observation.raw_text)
        if candidate is None:
            continue
        saw_visible_digits = True
        conf = float(observation.confidence)
        if conf < min_frame_confidence:
            continue
        if roster_exact is None:
            in_roster_scores[candidate] += conf
            in_roster_counts[candidate] += 1
        else:
            canonical, in_roster = _canonicalize_against_roster(
                candidate, roster_exact, roster_by_int
            )
            if in_roster:
                in_roster_scores[canonical] += conf
                in_roster_counts[canonical] += 1
            else:
                out_of_roster_scores[candidate] += conf

    ranked = tuple(sorted(in_roster_scores.items(), key=lambda item: (-item[1], item[0])))
    out_total = sum(out_of_roster_scores.values())
    out_best = max(out_of_roster_scores.values(), default=0.0)

    if not ranked:
        if out_total > 0:
            return NumberResolution(None, "candidate", 0.0)
        if saw_visible_digits:
            return NumberResolution(None, "unreadable", 0.0)
        return NumberResolution(None, "not_visible", 0.0)

    in_total = sum(score for _, score in ranked)
    total = in_total + out_total
    winner, winner_score = ranked[0]
    share_confidence = winner_score / total if total else 0.0
    mean_frame_confidence = winner_score / max(in_roster_counts[winner], 1)
    calibrated_confidence = min(share_confidence, mean_frame_confidence)

    # If an out-of-roster reading (e.g. opponent jersey) dominates or closely contests
    # the top roster candidate, refuse to confirm.
    if out_best > 0 and (winner_score - out_best < margin * total or out_best >= winner_score):
        return NumberResolution(None, "candidate", calibrated_confidence, ranked)
    if len(ranked) > 1 and winner_score - ranked[1][1] < margin * total:
        return NumberResolution(None, "candidate", calibrated_confidence, ranked)
    if calibrated_confidence < min_confidence:
        return NumberResolution(None, "unreadable", calibrated_confidence, ranked)
    winner_frames = in_roster_counts[winner]
    if winner_frames < min_agreeing_frames and mean_frame_confidence < single_frame_min_confidence:
        return NumberResolution(None, "candidate", calibrated_confidence, ranked)
    return NumberResolution(winner, "confirmed", calibrated_confidence, ranked)


resolve_number_observations = aggregate_number_candidates
