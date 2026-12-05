"""Run the upgraded Spike-Trace identity pipeline across multi-rally batches
for USA vs Germany (720p, near + far) and Rangitoto (1080p, near), producing
unified ``identity_results.json`` + thumbnails ready for ``tools/review_identity.py``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spiketrace.identity import (
    HsvRange,
    TeamColorProfile,
    YoloPoseTracker,
    build_identity_results_payload,
    build_number_recognizer,
    resolve_track_identities,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POSE_WEIGHTS = REPO_ROOT / "checkpoints" / "yolo11s-pose.pt"


@dataclass(frozen=True)
class RallySegmentSpec:
    prefix: str
    start_s: float
    end_s: float
    court_side: str
    court_roi: tuple[int, int, int, int]
    min_box_height: int


def run_match_batch(
    *,
    tracker: YoloPoseTracker,
    recognizer: Any,
    video_path: Path,
    video_id: str,
    target_team: str,
    roster: tuple[str, ...],
    team_profile: TeamColorProfile,
    rallies: list[RallySegmentSpec],
    output_dir: Path,
    frame_step: int = 2,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = output_dir / "thumbnails"
    all_records = []
    agg_split_stats = {"raw_tracks": 0, "splits_triggered": 0, "pure_tracks": 0}

    for rally in rallies:
        print(
            f"  [{video_id}] {rally.prefix} ({rally.court_side}, "
            f"{rally.start_s:.1f}-{rally.end_s:.1f}s)...",
            flush=True,
        )
        segments, stats = tracker.track_video_segment(
            video_path,
            rally.start_s,
            rally.end_s,
            court_side=rally.court_side,
            court_roi=rally.court_roi,
            min_box_height=rally.min_box_height,
            frame_step=frame_step,
            team_profile=team_profile,
            track_id_prefix=rally.prefix,
        )
        for k in agg_split_stats:
            agg_split_stats[k] += stats[k]

        records = resolve_track_identities(
            segments,
            recognizer,
            target_team_key=target_team.lower(),
            roster=roster,
            thumbnails_dir=thumbs_dir,
            thumbnails_rel_root=output_dir,
        )
        all_records.extend(records)
        confirmed = sum(1 for r in records if r.assignment.confirmed)
        pending = sum(1 for r in records if r.review_status == "pending")
        print(
            f"    -> pure={len(segments)}, resolved={len(records)}, "
            f"confirmed={confirmed}, pending={pending}",
            flush=True,
        )

    model_versions = {
        "detector": tracker.model_version,
        "tracker": "botsort-fixed-reid+chroma-purity-v1",
        "ocr": recognizer.model_version,
        "resolver": "aggregate-v3+ocr-jump-split+concurrent-uniqueness-v1",
    }
    payload = build_identity_results_payload(
        video_id=video_id,
        target_team=target_team,
        records=all_records,
        model_versions=model_versions,
        split_stats=agg_split_stats,
    )
    # Add near/far breakdown into summary for quick diagnostics
    side_breakdown: dict[str, dict[str, int]] = {}
    for rec in all_records:
        side = rec.assignment.court_side
        bucket = side_breakdown.setdefault(
            side, {"total": 0, "target": 0, "confirmed": 0, "pending": 0}
        )
        bucket["total"] += 1
        if rec.assignment.team in {"target", "usa"}:
            bucket["target"] += 1
        if rec.assignment.confirmed:
            bucket["confirmed"] += 1
        if rec.review_status == "pending":
            bucket["pending"] += 1
    payload["summary"]["by_court_side"] = side_breakdown

    out_path = output_dir / "identity_results.json"
    tmp_path = output_dir / ".identity_results.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return payload


def main() -> None:
    t0 = time.perf_counter()
    print("Loading YOLO pose + RapidDet+PARSeq recognizer on GPU...", flush=True)
    tracker = YoloPoseTracker(POSE_WEIGHTS, device="cuda")
    recognizer = build_number_recognizer("rapiddet_parseq", device="cuda")

    usa_video = (
        REPO_ROOT
        / "data"
        / "USA vs Germany _ Men's Volleyball _ Full Match _ 2024 Olympics [ylqePmC_klo].mp4"
    )
    usa_profile = TeamColorProfile(
        main_jerseys=(HsvRange(95, 145, s_min=45, v_max=175),),
        # USA libero wears bright red (#22); Germany libero (#10) is darker red/black
        libero_jerseys=(HsvRange(158, 15, s_min=95, v_min=90),),
        opponent_jerseys=(HsvRange(0, 179, s_max=44, v_min=140),),
    )
    usa_rallies = [
        RallySegmentSpec("s2near", 2375.0, 2387.0, "near", (140, 395, 1140, 720), 95),
        RallySegmentSpec("s4near", 5650.0, 5669.0, "near", (140, 395, 1140, 720), 95),
        RallySegmentSpec("s1far", 837.0, 846.0, "far", (240, 200, 1040, 410), 48),
        RallySegmentSpec("s3far", 4209.0, 4222.0, "far", (240, 200, 1040, 410), 48),
    ]
    usa_payload = run_match_batch(
        tracker=tracker,
        recognizer=recognizer,
        video_path=usa_video,
        video_id="usa-germany-2024-bench-v1",
        target_team="USA",
        roster=("1", "2", "4", "5", "8", "9", "11", "12", "17", "19", "20", "22"),
        team_profile=usa_profile,
        rallies=usa_rallies,
        output_dir=REPO_ROOT / "outputs" / "identity-bench-usa",
    )

    rangi_video = (
        REPO_ROOT
        / "data"
        / "YTDown.com_YouTube_Rangitoto-vs-Taka-National-Final-Sets-1-_Media_k3PdQgm2jVs_001_1080p.mp4"
    )
    rangi_profile = TeamColorProfile(
        main_jerseys=(HsvRange(155, 18, s_min=45, v_min=35),),
        libero_jerseys=(HsvRange(95, 132, s_min=65, v_min=40),),
        out_of_scope_jerseys=(HsvRange(0, 179, v_max=34),),
    )
    rangi_rallies = [
        RallySegmentSpec("r1", 2418.0, 2434.0, "near", (200, 480, 1480, 1080), 140),
        RallySegmentSpec("r2", 3804.0, 3820.0, "near", (200, 480, 1480, 1080), 140),
        RallySegmentSpec("r3", 5880.0, 5896.0, "near", (200, 480, 1480, 1080), 140),
    ]
    rangi_payload = run_match_batch(
        tracker=tracker,
        recognizer=recognizer,
        video_path=rangi_video,
        video_id="rangitoto-bench-v1",
        target_team="Rangitoto",
        roster=("1", "2", "3", "4", "5", "7", "8", "9", "10", "11", "12"),
        team_profile=rangi_profile,
        rallies=rangi_rallies,
        output_dir=REPO_ROOT / "outputs" / "identity-bench-rangitoto",
    )

    print("\n=== BENCHMARK BATCH SUMMARY ===", flush=True)
    print("USA (720p near+far):", json.dumps(usa_payload["summary"], indent=2), flush=True)
    print("Rangitoto (1080p near):", json.dumps(rangi_payload["summary"], indent=2), flush=True)
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
