"""End-to-end real-video validation of VballNet ball + 2D Pose primary-actor attribution
on USA vs Germany (B02-R01..R04, 16 human-confirmed action windows).

Reuses:
- ``spiketrace.ball_pose.extract_segment_ball_pose`` (VballNetV4c + GridV2b + RAVEL-VB-013 + YOLO-Pose)
- ``spiketrace.identity`` (BoT-SORT + RapidDet+PARSeq + ``resolve_primary_actors_for_events``)

Outputs:
- ``outputs/identity-actor-usa/primary_actor_audit.json``
- ``outputs/identity-actor-usa/primary_actor_audit.jpg`` (visual verification with ball + actor box)
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont

from spiketrace.ball_pose import (
    extract_segment_ball_pose,
    load_ball_pose_cache,
    save_ball_pose_cache,
)
from spiketrace.domain import ActionEvent
from spiketrace.identity import (
    HsvRange,
    TeamColorProfile,
    YoloPoseTracker,
    apply_identity_assignments,
    apply_identity_reviews,
    build_identity_results_payload,
    build_number_recognizer,
    load_identity_results,
    load_or_init_reviews,
    load_spatial_tracks_from_results,
    resolve_primary_actors_for_events,
    resolve_track_identities,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "outputs" / "identity-actor-usa"
PRIOR_REVIEWS_DIR = REPO_ROOT / "outputs" / "identity-bench-usa"
CSV_PATH = REPO_ROOT / "data" / "annotations" / "usa_germany_2024_annotations_expanded_batch_02.csv"
VIDEO_PATH = (
    REPO_ROOT
    / "data"
    / "USA vs Germany _ Men's Volleyball _ Full Match _ 2024 Olympics [ylqePmC_klo].mp4"
)
POSE_WEIGHTS = REPO_ROOT / "checkpoints" / "yolo11s-pose.pt"
V4C_WEIGHTS = REPO_ROOT / "checkpoints" / "vballnet" / "VballNetV4c_seq9_grayscale_20260908_213829.onnx"
GRID_WEIGHTS = REPO_ROOT / "checkpoints" / "vballnet" / "VballNetGridV2b_seq9_grayscale_20260909_001145.onnx"
RAVEL_WEIGHTS = REPO_ROOT / "checkpoints" / "vballnet" / "RAVEL-VB-013-9f.onnx"

USA_ROSTER = ("1", "2", "4", "5", "8", "9", "11", "12", "17", "19", "20", "22")


@dataclass(frozen=True)
class RallySpec:
    rally_id: str
    start_s: float
    end_s: float
    side: str
    court_roi: tuple[int, int, int, int]
    min_box_h: int


RALLIES = [
    RallySpec("s1far", 837.0, 846.0, "far", (240, 200, 1040, 415), 38),
    RallySpec("s2near", 2375.0, 2387.0, "near", (140, 395, 1140, 720), 95),
    RallySpec("s3far", 4209.0, 4222.0, "far", (240, 200, 1040, 415), 38),
    RallySpec("s4near", 5650.0, 5669.0, "near", (140, 395, 1140, 720), 95),
]


def load_rally_events(rally: RallySpec) -> list[tuple[ActionEvent, tuple[int, int, int, int]]]:
    rows: list[tuple[ActionEvent, tuple[int, int, int, int]]] = []
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_idx, row in enumerate(csv.DictReader(handle), start=1):
            label = row["label"].strip()
            if label == "background":
                continue
            start_s = float(row["start_seconds"])
            end_s = float(row["end_seconds"])
            if start_s >= rally.start_s - 0.5 and end_s <= rally.end_s + 0.5:
                crop = (
                    int(row["crop_x1"]),
                    int(row["crop_y1"]),
                    int(row["crop_x2"]),
                    int(row["crop_y2"]),
                )
                evt = ActionEvent(
                    video_id="usa-germany-2024-olympics",
                    event_id=f"evt_{rally.rally_id}_{row_idx:03d}",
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
                rows.append((evt, crop))
    rows.sort(key=lambda item: item[0].start_ms)
    return rows


def fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:04.1f}"


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUTPUT_DIR / "ball_pose_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load prior human review decisions if available (to carry over reviewed track_ids)
    prior_decisions: dict[str, Any] = {}
    if (PRIOR_REVIEWS_DIR / "identity_reviews.json").is_file():
        p_res, p_sha = load_identity_results(PRIOR_REVIEWS_DIR)
        p_rev, _ = load_or_init_reviews(PRIOR_REVIEWS_DIR, p_res, source_results_sha256=p_sha)
        prior_decisions = dict(p_rev.get("decisions", {}))
        print(f"Loaded {len(prior_decisions)} prior human track reviews.", flush=True)

    usa_profile = TeamColorProfile(
        main_jerseys=(HsvRange(95, 145, s_min=45, v_max=175),),
        libero_jerseys=(HsvRange(158, 15, s_min=95, v_min=90),),
        opponent_jerseys=(HsvRange(0, 179, s_max=44, v_min=140),),
    )

    # Step 1: Build identity results WITH full per-frame trajectory (or reuse cached)
    id_json_path = OUTPUT_DIR / "identity_results.json"
    if id_json_path.is_file():
        print(f"Reusing cached identity results: {id_json_path}", flush=True)
        identity_payload = json.loads(id_json_path.read_text(encoding="utf-8"))
    else:
        print("Running YOLO pose tracking (with full trajectory) + RapidDet+PARSeq...", flush=True)
        tracker = YoloPoseTracker(POSE_WEIGHTS, device="cuda")
        recognizer = build_number_recognizer("rapiddet_parseq", device="cuda")
        all_records = []
        for rally in RALLIES:
            print(f"  [identity] {rally.rally_id} ({rally.side}, {rally.start_s}-{rally.end_s}s)...", flush=True)
            segs, _ = tracker.track_video_segment(
                VIDEO_PATH,
                rally.start_s,
                rally.end_s,
                court_side=rally.side,
                court_roi=rally.court_roi,
                min_box_height=rally.min_box_h,
                frame_step=2,
                team_profile=usa_profile,
                track_id_prefix=rally.rally_id,
            )
            recs = resolve_track_identities(
                segs,
                recognizer,
                target_team_key="usa",
                roster=USA_ROSTER,
                thumbnails_dir=OUTPUT_DIR / "thumbnails",
                thumbnails_rel_root=OUTPUT_DIR,
            )
            all_records.extend(recs)
        identity_payload = build_identity_results_payload(
            video_id="usa-germany-2024-actor-audit",
            target_team="USA",
            records=all_records,
            model_versions={
                "detector": tracker.model_version,
                "tracker": "botsort-fixed-reid+chroma-purity-v1",
                "ocr": recognizer.model_version,
                "resolver": "aggregate-v3+ocr-jump-split+concurrent-uniqueness-v1",
            },
        )
        id_json_path.write_text(
            json.dumps(identity_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Apply matching prior human reviews onto the newly saved trajectory payload
    valid_tids = {str(t["track_id"]) for t in identity_payload["tracks"]}
    matched_decisions = {tid: dec for tid, dec in prior_decisions.items() if tid in valid_tids}
    reviews_payload = {"decisions": matched_decisions}
    spatial_tracks = load_spatial_tracks_from_results(identity_payload, reviews_payload)
    merged_assignments = apply_identity_reviews(identity_payload, reviews_payload)
    print(
        f"Spatial tracks ready: {len(spatial_tracks)} total, "
        f"{sum(1 for t in spatial_tracks if t.assignment.confirmed)} confirmed target "
        f"(carried over {len(matched_decisions)} human reviews).",
        flush=True,
    )

    # Step 2: Extract/load VballNetV4c + GridV2b + RAVEL-VB-013 + YOLO-Pose cache per rally
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    all_audit_rows: list[dict[str, Any]] = []
    visual_cards: list[tuple[Image.Image, list[str]]] = []

    for rally in RALLIES:
        npz_path = cache_dir / f"{rally.rally_id}.npz"
        if npz_path.is_file():
            print(f"  [ball_pose] loading cached {npz_path.name}...", flush=True)
            bp_cache = load_ball_pose_cache(npz_path)
        else:
            print(
                f"  [ball_pose] extracting V4c + GridV2b + RAVEL + Pose for {rally.rally_id}...",
                flush=True,
            )
            bp_cache = extract_segment_ball_pose(
                VIDEO_PATH,
                start_seconds=rally.start_s,
                end_seconds=rally.end_s,
                v4c_model_path=V4C_WEIGHTS if V4C_WEIGHTS.is_file() else None,
                grid_model_path=GRID_WEIGHTS if GRID_WEIGHTS.is_file() else None,
                ravel_model_path=RAVEL_WEIGHTS if RAVEL_WEIGHTS.is_file() else None,
                pose_model_path=POSE_WEIGHTS,
                target_fps=30.0,
                pose_stride=2,
                pose_device="0",
            )
            save_ball_pose_cache(bp_cache, npz_path)

        rally_event_pairs = load_rally_events(rally)
        rally_events = [evt for evt, _ in rally_event_pairs]
        naive_joined = apply_identity_assignments(rally_events, merged_assignments)
        actor_results = resolve_primary_actors_for_events(
            rally_events,
            spatial_tracks,
            bp_cache,
        )

        for (evt, crop), naive_evt, actor in zip(rally_event_pairs, naive_joined, actor_results):
            render_ms = (
                actor.best_timestamp_ms
                if actor.best_timestamp_ms is not None
                else (evt.start_ms + evt.end_ms) // 2
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((render_ms / 1000.0) * fps))
            ok, frame = cap.read()
            if ok and frame is not None:
                annotated = frame.copy()
                # Draw all confirmed peer boxes at render_ms in dim cyan
                for trk in spatial_tracks:
                    if not trk.assignment.confirmed:
                        continue
                    tbox = trk.box_near(render_ms, max_delta_ms=140)
                    if tbox is None:
                        continue
                    x1, y1, x2, y2 = (round(v) for v in tbox)
                    is_sel = trk.track_id == actor.selected_track_id
                    color = (40, 235, 90) if is_sel else (210, 180, 60)
                    thick = 3 if is_sel else 1
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick)
                    cv2.putText(
                        annotated,
                        f"#{trk.assignment.number}",
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65 if is_sel else 0.5,
                        color,
                        2 if is_sel else 1,
                        cv2.LINE_AA,
                    )
                # Draw VballNet fused ball position in bright yellow
                if actor.best_ball_xy is not None:
                    bx, by = round(actor.best_ball_xy[0]), round(actor.best_ball_xy[1])
                    cv2.circle(annotated, (bx, by), 11, (0, 235, 255), 2)
                    cv2.circle(annotated, (bx, by), 3, (0, 80, 255), -1)

                cx1, cy1, cx2, cy2 = crop
                sub = annotated[cy1:cy2, cx1:cx2]
                pil = Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB))
                pil.thumbnail((460, 240), Image.Resampling.LANCZOS)
            else:
                pil = Image.new("RGB", (460, 240), (28, 28, 34))

            top_cands = ", ".join(
                f"#{c.player_number}(s={c.score:.2f},d={c.min_ball_dist_norm:.2f},tp={c.ravel_touch_prob:.2f})"
                for c in actor.candidates[:3]
            )
            row_dict = {
                "rally_id": rally.rally_id,
                "side": rally.side,
                "naive_number": naive_evt.player_number,
                **actor.to_dict(),
            }
            all_audit_rows.append(row_dict)
            visual_cards.append(
                (
                    pil,
                    [
                        f"{rally.rally_id} [{rally.side}] {evt.action.upper()} ({fmt_ms(evt.start_ms)}-{fmt_ms(evt.end_ms)})",
                        f"VballNet+Pose: {actor.status.upper()} -> #{actor.player_number or 'Unknown'} (conf={actor.confidence:.2f}) | Naive: #{naive_evt.player_number or '-'}",
                        f"Top cands: {top_cands or actor.reason}",
                    ],
                )
            )

    cap.release()

    # Render 2-column visual sheet
    cols = 2
    rows_n = (len(visual_cards) + cols - 1) // cols
    card_w, card_h = 480, 315
    pad = 12
    header_h = 42
    canvas = Image.new(
        "RGB",
        (cols * (card_w + pad) + pad, header_h + rows_n * (card_h + pad) + pad),
        (16, 18, 24),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (14, 14),
        "USA (B02-R01..R04) - VballNet Ball + 2D Pose Primary Actor Attribution (Yellow=Ball, Green=Selected Actor)",
        fill=(245, 245, 250),
        font=font,
    )
    for idx, (img, lines) in enumerate(visual_cards):
        r, c = divmod(idx, cols)
        x0 = pad + c * (card_w + pad)
        y0 = header_h + r * (card_h + pad)
        draw.rectangle([x0, y0, x0 + card_w, y0 + card_h], fill=(24, 27, 36), outline=(55, 62, 78))
        canvas.paste(img, (x0 + (card_w - img.width) // 2, y0 + 6))
        for li, line in enumerate(lines):
            color = (
                (240, 245, 255)
                if li == 0
                else ((140, 245, 175) if "CONFIRMED" in line else (250, 210, 125))
                if li == 1
                else (175, 195, 225)
            )
            draw.text((x0 + 10, y0 + 250 + li * 20), line[:78], fill=color, font=font)

    out_img = OUTPUT_DIR / "primary_actor_audit.jpg"
    canvas.save(out_img, quality=92)

    summary = {
        "total_events": len(all_audit_rows),
        "confirmed": sum(1 for r in all_audit_rows if r["status"] == "confirmed"),
        "ambiguous": sum(1 for r in all_audit_rows if r["status"] == "ambiguous"),
        "unresolved": sum(1 for r in all_audit_rows if r["status"] == "unresolved"),
        "by_side": {
            side: {
                "events": sum(1 for r in all_audit_rows if r["side"] == side),
                "confirmed": sum(
                    1 for r in all_audit_rows if r["side"] == side and r["status"] == "confirmed"
                ),
                "ambiguous": sum(
                    1 for r in all_audit_rows if r["side"] == side and r["status"] == "ambiguous"
                ),
                "unresolved": sum(
                    1 for r in all_audit_rows if r["side"] == side and r["status"] == "unresolved"
                ),
            }
            for side in ("near", "far")
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "events": all_audit_rows,
    }
    out_json = OUTPUT_DIR / "primary_actor_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== PRIMARY ACTOR SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "events"}, indent=2), flush=True)
    for row in all_audit_rows:
        print(
            f"  {row['rally_id']:6s} [{row['side']:4s}] {row['action']:7s} "
            f"| naive=#{row['naive_number']!s:>4s} "
            f"-> actor={row['status']:10s} #{row['player_number']!s:>4s} "
            f"(conf={row['confidence']:.2f}, reason={row['reason']})",
            flush=True,
        )
    print(f"\nSaved visual audit -> {out_img}", flush=True)


if __name__ == "__main__":
    main()
