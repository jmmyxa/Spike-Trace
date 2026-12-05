"""Audit end-to-end join between confirmed USA action windows (B02-R01..R04)
and merged (auto + human-reviewed) player identity tracks.

Exports:
- ``outputs/identity-bench-usa/action_identity_join_audit.json``
- ``outputs/identity-bench-usa/action_identity_join_audit.jpg`` (visual verification sheet)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont

from spiketrace.domain import ActionEvent
from spiketrace.identity import (
    TARGET_TEAMS,
    apply_identity_assignments,
    apply_identity_reviews,
    load_identity_results,
    load_or_init_reviews,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "annotations" / "usa_germany_2024_annotations_expanded_batch_02.csv"
VIDEO_PATH = (
    REPO_ROOT
    / "data"
    / "USA vs Germany _ Men's Volleyball _ Full Match _ 2024 Olympics [ylqePmC_klo].mp4"
)
IDENTITY_DIR = REPO_ROOT / "outputs" / "identity-bench-usa"

RALLY_WINDOWS = [
    ("s1far", 837.0, 846.0, "far"),
    ("s2near", 2375.0, 2387.0, "near"),
    ("s3far", 4209.0, 4222.0, "far"),
    ("s4near", 5650.0, 5669.0, "near"),
]


def load_b02_action_events() -> list[tuple[str, ActionEvent, tuple[int, int, int, int]]]:
    events: list[tuple[str, ActionEvent, tuple[int, int, int, int]]] = []
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_idx, row in enumerate(csv.DictReader(handle), start=1):
            label = row["label"].strip()
            if label == "background":
                continue
            start_s = float(row["start_seconds"])
            end_s = float(row["end_seconds"])
            matched_rally = None
            for rname, rstart, rend, _ in RALLY_WINDOWS:
                if start_s >= rstart - 0.5 and end_s <= rend + 0.5:
                    matched_rally = rname
                    break
            if matched_rally is None:
                continue
            crop = (
                int(row["crop_x1"]),
                int(row["crop_y1"]),
                int(row["crop_x2"]),
                int(row["crop_y2"]),
            )
            evt = ActionEvent(
                video_id="usa-germany-2024-olympics",
                event_id=f"evt_{matched_rally}_{row_idx:03d}",
                start_ms=round(start_s * 1000.0),
                end_ms=round(end_s * 1000.0),
                action=label,
                confidence=1.0,
                team_side=row["team_side"].strip() or None,
                player_number=None,
                status="confirmed",
                model_version="human-ground-truth",
                source="batch_02_manifest",
            )
            events.append((matched_rally, evt, crop))
    events.sort(key=lambda item: item[1].start_ms)
    return events


def fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:04.1f}"


def main() -> None:
    results_payload, sha = load_identity_results(IDENTITY_DIR)
    reviews_payload, _ = load_or_init_reviews(
        IDENTITY_DIR, results_payload, source_results_sha256=sha
    )
    assignments = apply_identity_reviews(results_payload, reviews_payload)
    confirmed_target = [a for a in assignments if a.confirmed and a.team in TARGET_TEAMS]

    action_rows = load_b02_action_events()
    events_only = [evt for _, evt, _ in action_rows]
    joined_events = apply_identity_assignments(events_only, assignments)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    audit_entries: list[dict[str, Any]] = []
    tiles: list[tuple[Image.Image, list[str]]] = []

    for (rally_id, raw_evt, crop), joined_evt in zip(action_rows, joined_events):
        overlaps = [
            a
            for a in confirmed_target
            if a.start_ms < raw_evt.end_ms and a.end_ms > raw_evt.start_ms
        ]
        # Deduplicate overlapping numbers (keep highest confidence per number)
        by_num: dict[str, Any] = {}
        for a in overlaps:
            assert a.number is not None
            prev = by_num.get(a.number)
            if prev is None or a.assignment_confidence > prev.assignment_confidence:
                by_num[a.number] = a
        unique_nums = sorted(by_num.keys(), key=lambda s: int(s))

        mid_s = 0.5 * (raw_evt.start_ms + raw_evt.end_ms) / 1000.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(mid_s * fps))
        ok, frame = cap.read()
        if ok and frame is not None:
            x1, y1, x2, y2 = crop
            sub = frame[y1:y2, x1:x2]
            rgb = cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil.thumbnail((420, 220), Image.Resampling.LANCZOS)
        else:
            pil = Image.new("RGB", (420, 220), (30, 30, 35))

        entry = {
            "event_id": raw_evt.event_id,
            "rally_id": rally_id,
            "side": raw_evt.team_side,
            "action": raw_evt.action,
            "start_ms": raw_evt.start_ms,
            "end_ms": raw_evt.end_ms,
            "timecode": f"{fmt_ms(raw_evt.start_ms)}-{fmt_ms(raw_evt.end_ms)}",
            "overlapping_track_count": len(overlaps),
            "overlapping_unique_numbers": unique_nums,
            "naive_selected_number": joined_evt.player_number,
            "multiple_plausible_players": len(unique_nums) > 1,
        }
        audit_entries.append(entry)
        tiles.append(
            (
                pil,
                [
                    f"{rally_id} [{raw_evt.team_side}] {raw_evt.action.upper()} | {entry['timecode']}",
                    f"Confirmed players overlapping ({len(unique_nums)}): {', '.join('#' + n for n in unique_nums) or 'NONE'}",
                    (
                        f"Naive time-overlap pick: {'#' + joined_evt.player_number if joined_evt.player_number else 'Unknown'} "
                        f"{'(AMBIGUOUS - needs ball/pose actor!)' if len(unique_nums) > 1 else ('(UNIQUE!)' if len(unique_nums) == 1 else '(NO TRACK)')}"
                    ),
                ],
            )
        )

    cap.release()

    # Render 2-column visual audit contact sheet
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    card_w, card_h = 440, 295
    pad = 12
    header_h = 42
    canvas = Image.new("RGB", (cols * (card_w + pad) + pad, header_h + rows * (card_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (14, 14),
        "USA vs Germany (B02-R01..R04) - Real Action Events x Confirmed Player Identity Join Audit",
        fill=(245, 245, 250),
        font=font,
    )
    for idx, (img, lines) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (card_w + pad)
        y0 = header_h + r * (card_h + pad)
        draw.rectangle([x0, y0, x0 + card_w, y0 + card_h], fill=(26, 28, 36), outline=(55, 62, 78))
        canvas.paste(img, (x0 + (card_w - img.width) // 2, y0 + 6))
        for li, line in enumerate(lines):
            color = (240, 240, 245) if li == 0 else ((170, 240, 190) if li == 1 else (250, 215, 130))
            draw.text((x0 + 10, y0 + 230 + li * 19), line, fill=color, font=font)

    out_img = IDENTITY_DIR / "action_identity_join_audit.jpg"
    canvas.save(out_img, quality=92)

    summary = {
        "total_action_events": len(audit_entries),
        "zero_overlap_events": sum(1 for e in audit_entries if len(e["overlapping_unique_numbers"]) == 0),
        "unique_single_player_events": sum(1 for e in audit_entries if len(e["overlapping_unique_numbers"]) == 1),
        "multi_player_overlap_events": sum(1 for e in audit_entries if len(e["overlapping_unique_numbers"]) > 1),
        "by_side": {
            side: {
                "events": sum(1 for e in audit_entries if e["side"] == side),
                "has_confirmed_overlap": sum(
                    1 for e in audit_entries if e["side"] == side and e["overlapping_unique_numbers"]
                ),
                "unique_single": sum(
                    1 for e in audit_entries if e["side"] == side and len(e["overlapping_unique_numbers"]) == 1
                ),
                "multi_player": sum(
                    1 for e in audit_entries if e["side"] == side and len(e["overlapping_unique_numbers"]) > 1
                ),
            }
            for side in ("near", "far")
        },
        "events": audit_entries,
    }
    out_json = IDENTITY_DIR / "action_identity_join_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved visual audit sheet -> {out_img}")


if __name__ == "__main__":
    main()
