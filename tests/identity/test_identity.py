from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from spiketrace.ball_pose import BallPoseSegmentCache
from spiketrace.contacts import BallContact
from spiketrace.domain import ActionEvent
from spiketrace.identity import (
    FrameOcrPrediction,
    HsvRange,
    IdentityAssignment,
    NumberObservation,
    PlayerDetection,
    PureTrackSegment,
    TeamColorProfile,
    Track,
    TrackBoxSample,
    TrackedFrameObservation,
    TrackSpatialHistory,
    aggregate_number_candidates,
    apply_identity_assignments,
    apply_identity_reviews,
    apply_primary_actor_assignments,
    build_identity_results_payload,
    classify_jersey_team,
    create_review_server,
    crop_number_band,
    extract_jersey_digits,
    extract_torso_roi,
    find_ocr_number_split_timestamps,
    match_contact_to_track,
    resolve_concurrent_number_conflicts,
    resolve_primary_actors_for_events,
    resolve_track_identities,
    select_top_ocr_frames,
    split_track_by_purity,
    summarize_review_audit,
)


class _StubRecognizer:
    """Deterministic in-memory OCR recognizer for unit testing pipeline flows."""

    def __init__(self, responses: dict[int, FrameOcrPrediction]) -> None:
        self._responses = responses

    @property
    def model_version(self) -> str:
        return "stub-ocr-v1"

    def recognize(
        self, torso_bgr: np.ndarray, *, view_hint: str = "back"
    ) -> FrameOcrPrediction:
        tag = int(torso_bgr[0, 0, 0])
        return self._responses.get(tag, FrameOcrPrediction(None, 0.0, "", "none"))


class IdentityModelTests(unittest.TestCase):
    def test_court_side_and_team_are_independent(self):
        detection = PlayerDetection(
            frame_index=10,
            timestamp_ms=333,
            box_xyxy=(1, 2, 30, 80),
            confidence=0.9,
            court_side="near",
            team="unknown",
        )
        self.assertEqual(detection.court_side, "near")
        self.assertEqual(detection.team, "unknown")

    def test_track_requires_monotonic_detection_times(self):
        first = PlayerDetection(1, 100, (0, 0, 10, 20), 0.8)
        second = PlayerDetection(2, 90, (0, 0, 10, 20), 0.8)
        with self.assertRaises(ValueError):
            Track("trk-1", (first, second))

    def test_temporal_number_aggregation_preserves_leading_zero(self):
        resolution = aggregate_number_candidates(
            [
                NumberObservation(100, "08", 0.9),
                NumberObservation(200, "O8", 0.8),
                NumberObservation(300, "8", 0.7),
            ],
            roster=["08", "18"],
        )
        self.assertEqual(resolution.number, "08")
        self.assertEqual(resolution.status, "confirmed")

    def test_conflicting_numbers_remain_candidate(self):
        resolution = aggregate_number_candidates(
            [NumberObservation(100, "08", 0.8), NumberObservation(200, "18", 0.8)],
            roster=["08", "18"],
        )
        self.assertIsNone(resolution.number)
        self.assertEqual(resolution.status, "candidate")

    def test_low_confidence_noise_does_not_self_normalize_to_confirmed(self):
        resolution = aggregate_number_candidates(
            [
                NumberObservation(100, "1", 0.09),
                NumberObservation(200, "1", 0.07),
                NumberObservation(300, "10", 0.31),
            ],
            roster=["1", "10"],
        )
        self.assertIsNone(resolution.number)
        self.assertEqual(resolution.status, "unreadable")
        self.assertEqual(resolution.confidence, 0.0)

    def test_out_of_roster_opponent_blocks_noisy_roster_confirmation(self):
        # Opponent #10 read clearly on 4 frames, plus one stray roster vote #19
        resolution = aggregate_number_candidates(
            [
                NumberObservation(100, "10", 0.99),
                NumberObservation(200, "10", 1.00),
                NumberObservation(300, "10", 0.98),
                NumberObservation(400, "10", 0.99),
                NumberObservation(500, "19", 0.60),
            ],
            roster=["1", "2", "8", "11", "19", "22"],
        )
        self.assertIsNone(resolution.number)
        self.assertEqual(resolution.status, "candidate")

    def test_single_mediocre_frame_confidence_is_calibrated(self):
        resolution = aggregate_number_candidates(
            [NumberObservation(100, "9", 0.62)],
            roster=["9", "10"],
        )
        self.assertEqual(resolution.number, "9")
        self.assertEqual(resolution.status, "confirmed")
        self.assertAlmostEqual(resolution.confidence, 0.62, places=4)

    def test_single_weak_frame_blocked_when_multi_frame_agreement_required(self):
        # Simulates referee logo reading "2" once at 0.72: blocked by min_agreeing_frames=2
        blocked = aggregate_number_candidates(
            [NumberObservation(100, "2", 0.72)],
            roster=["1", "2", "10"],
            min_confidence=0.70,
            min_agreeing_frames=2,
            single_frame_min_confidence=0.85,
        )
        self.assertIsNone(blocked.number)
        self.assertEqual(blocked.status, "candidate")

        # Single crisp frame >= 0.85 still confirms cleanly
        crisp = aggregate_number_candidates(
            [NumberObservation(100, "2", 0.94)],
            roster=["1", "2", "10"],
            min_confidence=0.70,
            min_agreeing_frames=2,
            single_frame_min_confidence=0.85,
        )
        self.assertEqual(crisp.number, "2")
        self.assertEqual(crisp.status, "confirmed")


class IdentityEventAdapterTests(unittest.TestCase):
    def setUp(self):
        self.event = ActionEvent(
            video_id="match",
            event_id="evt_000001",
            start_ms=1000,
            end_ms=2000,
            action="attack",
            confidence=0.9,
            team_side=None,
            player_number=None,
            status="predicted",
            model_version="test-v1",
        )

    def assignment(self, **overrides):
        values = {
            "track_id": "trk-1",
            "start_ms": 1100,
            "end_ms": 1900,
            "court_side": "near",
            "team": "usa",
            "identity_ref": "usa:08",
            "number": "08",
            "identity_status": "confirmed",
            "number_status": "confirmed",
            "assignment_confidence": 0.8,
            "number_confidence": 0.9,
            "visibility_state": "back_only",
        }
        values.update(overrides)
        return IdentityAssignment(**values)

    def test_maps_only_confirmed_usa_assignment(self):
        [event] = apply_identity_assignments([self.event], [self.assignment()])
        self.assertEqual(event.team_side, "near")
        self.assertEqual(event.player_number, "08")

    def test_maps_generic_target_team_assignment(self):
        [event] = apply_identity_assignments(
            [self.event],
            [self.assignment(team="target", identity_ref="rangitoto:10", number="10")],
        )
        self.assertEqual(event.team_side, "near")
        self.assertEqual(event.player_number, "10")

    def test_unknown_or_opponent_does_not_pollute_event(self):
        result = apply_identity_assignments(
            [self.event],
            [
                self.assignment(team="opponent"),
                self.assignment(track_id="trk-2", identity_status="candidate"),
            ],
        )
        self.assertIsNone(result[0].team_side)
        self.assertIsNone(result[0].player_number)


class TrackerAndOcrUnitTests(unittest.TestCase):
    def _make_keypoints(self, *, shoulder_dx: float, face_conf: float, torso_conf: float):
        xy = np.zeros((17, 2), dtype=np.float64)
        conf = np.zeros(17, dtype=np.float64)
        xy[0] = (100.0, 40.0)
        xy[1] = (95.0, 38.0)
        xy[2] = (105.0, 38.0)
        conf[0:3] = face_conf
        xy[5] = (100.0 - shoulder_dx / 2, 60.0)
        xy[6] = (100.0 + shoulder_dx / 2, 60.0)
        xy[11] = (100.0 - shoulder_dx / 2, 140.0)
        xy[12] = (100.0 + shoulder_dx / 2, 140.0)
        conf[[5, 6, 11, 12]] = torso_conf
        return xy, conf

    def test_extract_torso_roi_distinguishes_back_front_side_and_occluded(self):
        xy, conf = self._make_keypoints(shoulder_dx=40.0, face_conf=0.1, torso_conf=0.9)
        back = extract_torso_roi((720, 1280), xy, conf)
        self.assertIsNotNone(back.box_xyxy)
        self.assertEqual(back.view_hint, "back")

        xy, conf = self._make_keypoints(shoulder_dx=40.0, face_conf=0.8, torso_conf=0.9)
        front = extract_torso_roi((720, 1280), xy, conf)
        self.assertEqual(front.view_hint, "front")

        xy, conf = self._make_keypoints(shoulder_dx=12.0, face_conf=0.1, torso_conf=0.9)
        side = extract_torso_roi((720, 1280), xy, conf)
        self.assertEqual(side.view_hint, "side")

        xy, conf = self._make_keypoints(shoulder_dx=40.0, face_conf=0.1, torso_conf=0.15)
        occluded = extract_torso_roi((720, 1280), xy, conf)
        self.assertIsNone(occluded.box_xyxy)
        self.assertEqual(occluded.view_hint, "occluded")

    def test_split_track_by_purity_splits_on_chroma_swap_and_gap_not_single_spike(self):
        obs: list[TrackedFrameObservation] = []
        # 8 frames of blue libero (a=130, b=95), with 1 transient spike at index 3
        for i in range(8):
            chroma = (175.0, 145.0) if i == 3 else (130.0, 95.0)
            obs.append(
                TrackedFrameObservation(
                    frame_index=i * 2,
                    timestamp_ms=i * 66,
                    box_xyxy=(10.0, 10.0, 60.0, 160.0),
                    det_confidence=0.9,
                    torso_height=60,
                    keypoint_confidence=0.9,
                    torso_chroma_ab=chroma,
                )
            )
        # 8 frames after jersey swap to maroon (a=175, b=145)
        for i in range(8, 16):
            obs.append(
                TrackedFrameObservation(
                    frame_index=i * 2,
                    timestamp_ms=i * 66,
                    box_xyxy=(10.0, 10.0, 60.0, 160.0),
                    det_confidence=0.9,
                    torso_height=60,
                    keypoint_confidence=0.9,
                    torso_chroma_ab=(175.0, 145.0),
                )
            )
        segs, splits = split_track_by_purity(obs, min_frames=6, chroma_jump_threshold=26.0)
        self.assertEqual(splits, 1)
        self.assertEqual(len(segs), 2)
        self.assertEqual(len(segs[0]), 8)
        self.assertEqual(len(segs[1]), 8)

    def test_select_top_ocr_frames_prefers_spaced_non_side_crops(self):
        dummy = np.zeros((40, 30, 3), dtype=np.uint8)
        obs = [
            TrackedFrameObservation(
                frame_index=i,
                timestamp_ms=i * 33,
                box_xyxy=(0.0, 0.0, 50.0, 100.0),
                det_confidence=0.9,
                torso_height=40,
                view_hint="side" if i == 0 else "back",
                ocr_quality_score=1000.0 if i == 0 else float(100 - i),
                torso_crop_bgr=dummy,
            )
            for i in range(12)
        ]
        chosen = select_top_ocr_frames(obs, max_frames=3, min_frame_gap=4)
        self.assertEqual([item.frame_index for item in chosen], [1, 5, 9])

    def test_extract_jersey_digits_and_band_crop(self):
        self.assertEqual(extract_jersey_digits("19"), "19")
        self.assertEqual(extract_jersey_digits(" 08 "), "08")
        self.assertIsNone(extract_jersey_digits("RANGITOTO"))
        self.assertIsNone(extract_jersey_digits("RUSSELL 2"))
        self.assertIsNone(extract_jersey_digits("0"))
        self.assertIsNone(extract_jersey_digits("123"))

        img = np.zeros((100, 80, 3), dtype=np.uint8)
        back_band = crop_number_band(img, "back")
        front_band = crop_number_band(img, "front")
        self.assertLess(back_band.shape[0], img.shape[0])
        self.assertLess(front_band.shape[0], img.shape[0])

    def test_classify_jersey_team_supports_wraparound_hue_and_libero(self):
        profile = TeamColorProfile(
            main_jerseys=(HsvRange(155, 18, s_min=45, v_min=35),),
            libero_jerseys=(HsvRange(95, 132, s_min=65, v_min=40),),
            out_of_scope_jerseys=(HsvRange(0, 179, v_max=34),),
        )
        self.assertEqual(classify_jersey_team((170.0, 200.0, 80.0), profile)[0], "target")
        self.assertEqual(classify_jersey_team((112.0, 210.0, 70.0), profile)[0], "target")
        self.assertEqual(classify_jersey_team((115.0, 220.0, 15.0), profile)[0], "out_of_scope")


class PipelineAndConflictTests(unittest.TestCase):
    def test_concurrent_same_number_conflict_downgrades_tracks(self):
        strong = IdentityAssignment(
            track_id="trk_a",
            start_ms=1000,
            end_ms=3000,
            court_side="near",
            team="target",
            identity_ref="target:10",
            number="10",
            identity_status="confirmed",
            number_status="confirmed",
            assignment_confidence=0.95,
            number_confidence=0.96,
            visibility_state="back_only",
        )
        weak = IdentityAssignment(
            track_id="trk_b",
            start_ms=1200,
            end_ms=2600,
            court_side="near",
            team="target",
            identity_ref="target:10",
            number="10",
            identity_status="confirmed",
            number_status="confirmed",
            assignment_confidence=0.60,
            number_confidence=0.60,
            visibility_state="back_only",
        )
        resolved, conflicted = resolve_concurrent_number_conflicts([strong, weak])
        self.assertEqual(conflicted, {"trk_b"})
        self.assertTrue(resolved[0].confirmed)
        self.assertEqual(resolved[1].identity_status, "candidate")
        self.assertEqual(resolved[1].number_status, "candidate")

    def test_end_to_end_pipeline_resolution_and_payload_with_stub_ocr(self):
        def _make_seg(tid: str, tag: int, start_ms: int, team: str = "target") -> PureTrackSegment:
            crop = np.full((60, 40, 3), tag, dtype=np.uint8)
            obs = [
                TrackedFrameObservation(
                    frame_index=i * 4,
                    timestamp_ms=start_ms + i * 150,
                    box_xyxy=(10.0, 20.0, 70.0, 180.0),
                    det_confidence=0.95,
                    court_side="near",
                    torso_height=60,
                    torso_width=40,
                    keypoint_confidence=0.95,
                    view_hint="back",
                    ocr_quality_score=100.0,
                    torso_crop_bgr=crop,
                    body_crop_bgr=crop,
                )
                for i in range(6)
            ]
            return PureTrackSegment(
                track_id=tid,
                raw_track_id=tag,
                split_index=0,
                court_side="near",
                observations=obs,
                team=team,
                team_confidence=0.85 if team == "target" else 0.0,
            )

        recognizer = _StubRecognizer(
            {
                1: FrameOcrPrediction("10", 0.98, "10", "detector"),
                2: FrameOcrPrediction("9", 0.20, "9", "band_fallback"),
            }
        )
        records = resolve_track_identities(
            [_make_seg("trk_0001", 1, 1000), _make_seg("trk_0002", 2, 1000)],
            recognizer,
            target_team_key="rangitoto",
            roster=["9", "10", "11"],
        )
        self.assertTrue(records[0].assignment.confirmed)
        self.assertEqual(records[0].assignment.number, "10")
        self.assertEqual(records[0].review_status, "not_required")
        self.assertFalse(records[1].assignment.confirmed)
        self.assertEqual(records[1].review_status, "pending")

        event = ActionEvent(
            video_id="rangitoto",
            event_id="evt_0001",
            start_ms=1100,
            end_ms=1700,
            action="attack",
            confidence=0.9,
            team_side=None,
            player_number=None,
            status="predicted",
            model_version="test-v1",
        )
        payload = build_identity_results_payload(
            video_id="rangitoto",
            target_team="Rangitoto",
            records=records,
            model_versions={"detector": "stub", "tracker": "stub", "ocr": "stub", "resolver": "stub"},
            action_events=[event],
        )
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(payload["summary"]["confirmed_target_tracks"], 1)
        self.assertEqual(payload["summary"]["pending_review_count"], 1)
        self.assertEqual(payload["summary"]["joined_event_count"], 1)
        self.assertEqual(payload["event_assignments"][0]["number"], "10")

    def test_ocr_jump_splitter_separates_same_jersey_swap_and_ignores_jitter(self):
        # Clean transition #9 -> #1 should split at midpoint (350ms)
        swap_preds = [
            (100, FrameOcrPrediction("9", 0.95, "9", "detector")),
            (200, FrameOcrPrediction("9", 0.96, "9", "detector")),
            (500, FrameOcrPrediction("1", 0.94, "1", "detector")),
            (600, FrameOcrPrediction("1", 0.97, "1", "detector")),
        ]
        self.assertEqual(find_ocr_number_split_timestamps(swap_preds), [350])

        # Transient single-frame truncation 11 -> 1 -> 11 must NOT split
        jitter_preds = [
            (100, FrameOcrPrediction("11", 0.95, "11", "detector")),
            (200, FrameOcrPrediction("11", 0.96, "11", "detector")),
            (300, FrameOcrPrediction("1", 0.85, "1", "detector")),
            (400, FrameOcrPrediction("11", 0.97, "11", "detector")),
        ]
        self.assertEqual(find_ocr_number_split_timestamps(jitter_preds), [])
        obs = []
        for i in range(10):
            tag = 9 if i < 5 else 1
            crop = np.full((60, 40, 3), tag, dtype=np.uint8)
            obs.append(
                TrackedFrameObservation(
                    frame_index=i * 4,
                    timestamp_ms=1000 + i * 100,
                    box_xyxy=(10.0, 20.0, 70.0, 180.0),
                    det_confidence=0.95,
                    court_side="near",
                    torso_height=60,
                    torso_width=40,
                    keypoint_confidence=0.95,
                    view_hint="back",
                    ocr_quality_score=100.0,
                    torso_crop_bgr=crop,
                    body_crop_bgr=crop,
                )
            )
        mixed_seg = PureTrackSegment(
            track_id="trk_0005",
            raw_track_id=5,
            split_index=0,
            court_side="near",
            observations=obs,
            team="target",
            team_confidence=0.85,
        )
        recognizer = _StubRecognizer(
            {
                9: FrameOcrPrediction("9", 0.96, "9", "detector"),
                1: FrameOcrPrediction("1", 0.97, "1", "detector"),
            }
        )
        records = resolve_track_identities(
            [mixed_seg],
            recognizer,
            target_team_key="rangitoto",
            roster=["1", "9", "10"],
        )
        self.assertEqual(len(records), 2)
        self.assertEqual([r.assignment.number for r in records], ["9", "1"])
        self.assertTrue(all(r.assignment.confirmed for r in records))


class IdentityReviewWorkbenchTests(unittest.TestCase):
    def _sample_results_payload(self) -> dict:
        return {
            "format_version": 1,
            "video_id": "rangitoto-smoke",
            "run_id": "identity-test-run",
            "target_team": "Rangitoto",
            "model_versions": {"ocr": "rapiddet+parseq-v1"},
            "summary": {"total_tracks": 2},
            "tracks": [
                {
                    "track_id": "trk_0001",
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "frame_count": 30,
                    "court_side": "near",
                    "team": "target",
                    "identity_ref": "rangitoto:10",
                    "identity_status": "confirmed",
                    "number": "10",
                    "number_status": "confirmed",
                    "number_confidence": 0.98,
                    "assignment_confidence": 0.85,
                    "visibility_state": "back_only",
                    "candidates": [{"number": "10", "score": 5.8}],
                    "body_thumbnail": "thumbnails/trk_0001_body.jpg",
                    "evidence_frames": [],
                    "review_status": "not_required",
                    "review_reasons": [],
                },
                {
                    "track_id": "trk_0002",
                    "start_ms": 1200,
                    "end_ms": 2800,
                    "frame_count": 24,
                    "court_side": "near",
                    "team": "target",
                    "identity_ref": None,
                    "identity_status": "candidate",
                    "number": "11",
                    "number_status": "candidate",
                    "number_confidence": 0.95,
                    "assignment_confidence": 0.80,
                    "visibility_state": "back_only",
                    "candidates": [{"number": "11", "score": 4.5}],
                    "body_thumbnail": "thumbnails/trk_0002_body.jpg",
                    "evidence_frames": [],
                    "review_status": "pending",
                    "review_reasons": ["same_number_conflict"],
                },
            ],
            "event_assignments": [],
            "review_queue": [],
        }

    def test_review_http_server_persistence_audit_and_path_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            thumbs = root / "thumbnails"
            thumbs.mkdir()
            (thumbs / "trk_0001_body.jpg").write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
            (root / "secret.txt").write_text("do-not-expose", encoding="utf-8")
            results_path = root / "identity_results.json"
            results_path.write_text(
                json.dumps(self._sample_results_payload(), indent=2), encoding="utf-8"
            )

            server, session = create_review_server(root, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. HTML UI loads
                with urllib.request.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("Spike-Trace", resp.read().decode("utf-8"))

                # 2. Thumbnail serves, non-image/traversal rejected
                with urllib.request.urlopen(f"{base}/files/thumbnails/trk_0001_body.jpg") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(resp.read().startswith(b"\xff\xd8"))
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/files/secret.txt")
                self.assertEqual(ctx.exception.code, 404)

                # 3. Save decisions via POST and verify atomic file persistence
                for body in (
                    {"track_id": "trk_0001", "decision": "confirm_number", "confirmed_number": "10"},
                    {"track_id": "trk_0002", "decision": "opponent", "note": "net bleed"},
                ):
                    req = urllib.request.Request(
                        f"{base}/api/decision",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)
                        out = json.loads(resp.read().decode("utf-8"))
                        self.assertIn("audit", out)

                reviews_path = root / "identity_reviews.json"
                self.assertTrue(reviews_path.is_file())
                saved_reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
                self.assertEqual(saved_reviews["source_results_sha256"], session.results_sha256)
                self.assertEqual(len(saved_reviews["decisions"]), 2)

                # 4. Audit & merger
                audit = summarize_review_audit(session.results_payload, saved_reviews)
                self.assertEqual(audit["pending_remaining"], 0)
                self.assertEqual(audit["auto_confirmed_precision"], 1.0)
                merged = apply_identity_reviews(session.results_payload, saved_reviews)
                self.assertTrue(merged[0].confirmed)
                self.assertEqual(merged[0].number, "10")
                self.assertEqual(merged[1].team, "opponent")
                self.assertEqual(merged[1].identity_status, "rejected")

                # 5. Undo via DELETE
                del_req = urllib.request.Request(
                    f"{base}/api/decision/trk_0002", method="DELETE"
                )
                with urllib.request.urlopen(del_req) as resp:
                    self.assertEqual(resp.status, 200)
                    out = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(out["removed"])
                    self.assertEqual(out["audit"]["pending_remaining"], 1)

                # 6. Mixed track decision isolates track as rejected/unknown
                mix_req = urllib.request.Request(
                    f"{base}/api/decision",
                    data=json.dumps(
                        {"track_id": "trk_0002", "decision": "mixed_track", "note": "opp10+usa11"}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(mix_req) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(out["audit"]["mixed_track_count"], 1)
                merged_mix = apply_identity_reviews(session.results_payload, out["reviews"])
                self.assertEqual(merged_mix[1].identity_status, "rejected")
                self.assertEqual(merged_mix[1].team, "unknown")

                # 7. Batch confirm auto-confirmed tracks after clearing trk_0001
                urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/decision/trk_0001", method="DELETE")
                ).close()
                batch_req = urllib.request.Request(
                    f"{base}/api/batch_confirm",
                    data=json.dumps({}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(batch_req) as resp:
                    batch_out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(batch_out["count"], 1)
                    self.assertEqual(batch_out["confirmed_ids"], ["trk_0001"])
                    self.assertEqual(batch_out["audit"]["auto_confirmed_precision"], 1.0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


class PrimaryActorResolverTests(unittest.TestCase):
    def _make_spatial_track(
        self,
        tid: str,
        number: str,
        box: tuple[float, float, float, float],
        *,
        conf: float = 0.90,
        timestamps_ms: list[int],
    ) -> TrackSpatialHistory:
        assignment = IdentityAssignment(
            track_id=tid,
            start_ms=timestamps_ms[0],
            end_ms=timestamps_ms[-1],
            court_side="near",
            team="target",
            identity_ref=f"usa:{number}",
            number=number,
            identity_status="confirmed",
            number_status="confirmed",
            assignment_confidence=conf,
            number_confidence=conf,
            visibility_state="back_only",
        )
        return TrackSpatialHistory(
            track_id=tid,
            assignment=assignment,
            samples=tuple(TrackBoxSample(ts, box) for ts in timestamps_ms),
        )

    def test_match_contact_to_track_links_player_bbox_to_jersey_number(self):
        ts = [1000, 1066, 1133, 1200]
        trk_11 = self._make_spatial_track("trk_11", "11", (200.0, 200.0, 280.0, 420.0), timestamps_ms=ts)
        trk_22 = self._make_spatial_track("trk_22", "22", (600.0, 250.0, 680.0, 460.0), timestamps_ms=ts)
        contact = BallContact(
            frame_index=3,
            timestamp_seconds=1.10,
            team_side="near",
            score=2.5,
            dv_px_per_sec=900.0,
            ball_speed_px_per_sec=700.0,
            ravel_touch_prob=0.82,
            ball_player_dist_norm=0.22,
            ball_xy=(235.0, 195.0),
            player_bbox_xyxy=(204.0, 198.0, 282.0, 418.0),
            player_court_xy=(3.5, 11.0),
            player_index=0,
            ball_track_id=1,
        )
        resolved = match_contact_to_track(contact, [trk_11, trk_22], action="attack")
        self.assertEqual(resolved.status, "confirmed")
        self.assertEqual(resolved.player_number, "11")
        self.assertEqual(resolved.selected_track_id, "trk_11")

    def test_vballnet_ball_and_pose_picks_actual_hitter_over_higher_ocr_conf_teammate(self):
        # 30 frames (1.0s to 2.0s at 30 fps); ball flies into #11 at t=1.5s and rebounds
        n = 31
        ts_sec = np.linspace(1.0, 2.0, n, dtype=np.float64)
        ts_ms = [round(t * 1000.0) for t in ts_sec]
        w, h = 1280, 720

        # #22 (libero) has HIGHER OCR conf (0.99) far away; #11 has lower OCR conf (0.80) at contact
        box_11 = (300.0, 240.0, 380.0, 440.0)
        box_22 = (820.0, 340.0, 900.0, 540.0)
        trk_11 = self._make_spatial_track("trk_11", "11", box_11, conf=0.80, timestamps_ms=ts_ms)
        trk_22 = self._make_spatial_track("trk_22", "22", box_22, conf=0.99, timestamps_ms=ts_ms)

        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            if i <= 15:
                # Approaching #11's raised wrist at (340, 225)
                bx = 160.0 + (340.0 - 160.0) * (i / 15.0)
                by = 120.0 + (225.0 - 120.0) * (i / 15.0)
            else:
                # Spiked sharply back across the net after frame 15
                frac = (i - 15) / 15.0
                bx = 340.0 - 320.0 * frac
                by = 225.0 + 260.0 * frac
            ball_v4c[i] = [bx, by, 0.92]

        pose_boxes = np.zeros((n, 2, 5), dtype=np.float32)
        pose_kpts = np.zeros((n, 2, 17, 3), dtype=np.float32)
        for i in range(n):
            pose_boxes[i, 0] = [*box_11, 0.95]
            pose_boxes[i, 1] = [*box_22, 0.95]
            # #11 has wrist raised above shoulder near (340, 225)
            pose_kpts[i, 0, 5] = [325.0, 280.0, 0.9]
            pose_kpts[i, 0, 6] = [355.0, 280.0, 0.9]
            pose_kpts[i, 0, 9] = [340.0, 225.0, 0.9]
            pose_kpts[i, 0, 10] = [345.0, 230.0, 0.9]
            # #22 stands far away
            pose_kpts[i, 1, 5] = [845.0, 390.0, 0.9]
            pose_kpts[i, 1, 9] = [855.0, 430.0, 0.9]

        cache = BallPoseSegmentCache(
            timestamps=ts_sec,
            eff_fps=30.0,
            pose_stride=1,
            video_width=w,
            video_height=h,
            ball_v4c=ball_v4c,
            ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32),
            pose_boxes=pose_boxes,
            pose_kpts=pose_kpts,
            ravel_players=np.zeros((n, 1, 6), dtype=np.float32),
        )
        evt = ActionEvent(
            video_id="usa-germany",
            event_id="evt_attack_01",
            start_ms=1100,
            end_ms=1900,
            action="attack",
            confidence=0.95,
            team_side="near",
            player_number=None,
            status="confirmed",
            model_version="test-v1",
        )
        [actor] = resolve_primary_actors_for_events([evt], [trk_11, trk_22], cache)
        self.assertEqual(actor.status, "confirmed")
        self.assertEqual(actor.player_number, "11")
        self.assertLess(actor.candidates[0].min_ball_dist_norm, 0.15)
        self.assertGreater(actor.candidates[0].peak_dv_px_per_sec, 400.0)

        [joined] = apply_primary_actor_assignments([evt], [actor])
        self.assertEqual(joined.player_number, "11")
        self.assertEqual(joined.action, "attack")
        self.assertEqual(joined.start_ms, 1100)

    def test_ambiguous_when_two_teammates_equally_close_to_ball(self):
        n = 15
        ts_sec = np.linspace(1.0, 1.5, n, dtype=np.float64)
        ts_ms = [round(t * 1000.0) for t in ts_sec]
        # Two double-blockers standing side-by-side equidistant from the ball
        trk_08 = self._make_spatial_track("trk_08", "8", (400.0, 200.0, 480.0, 400.0), timestamps_ms=ts_ms)
        trk_19 = self._make_spatial_track("trk_19", "19", (500.0, 200.0, 580.0, 400.0), timestamps_ms=ts_ms)
        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        ball_v4c[:, 0] = 490.0  # Dead center between #8 and #19
        ball_v4c[:, 1] = 240.0
        ball_v4c[:, 2] = 0.90
        cache = BallPoseSegmentCache(
            timestamps=ts_sec,
            eff_fps=30.0,
            pose_stride=1,
            video_width=1280,
            video_height=720,
            ball_v4c=ball_v4c,
            ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32),
            pose_boxes=np.zeros((n, 1, 5), dtype=np.float32),
            pose_kpts=np.zeros((n, 1, 17, 3), dtype=np.float32),
            ravel_players=np.zeros((n, 1, 6), dtype=np.float32),
        )
        evt = ActionEvent(
            video_id="usa-germany",
            event_id="evt_block_01",
            start_ms=1050,
            end_ms=1450,
            action="block",
            confidence=0.9,
            team_side="near",
            player_number=None,
            status="confirmed",
            model_version="test-v1",
        )
        [actor] = resolve_primary_actors_for_events([evt], [trk_08, trk_19], cache)
        self.assertEqual(actor.status, "ambiguous")
        self.assertIsNone(actor.player_number)
        [joined] = apply_primary_actor_assignments([evt], [actor])
        self.assertIsNone(joined.player_number)

    def test_block_rejects_floor_bounce_below_player_waist(self):
        n = 15
        ts_sec = np.linspace(1.0, 1.5, n, dtype=np.float64)
        ts_ms = [round(t * 1000.0) for t in ts_sec]
        # Player box y=450..650; ball bounces on floor near shoes at y=620 (below waist!)
        trk_02 = self._make_spatial_track("trk_02", "2", (450.0, 450.0, 530.0, 650.0), timestamps_ms=ts_ms)
        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        ball_v4c[:, 0] = 490.0
        ball_v4c[:, 1] = 620.0
        ball_v4c[:, 2] = 0.92
        cache = BallPoseSegmentCache(
            timestamps=ts_sec,
            eff_fps=30.0,
            pose_stride=1,
            video_width=1280,
            video_height=720,
            ball_v4c=ball_v4c,
            ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32),
            pose_boxes=np.zeros((n, 1, 5), dtype=np.float32),
            pose_kpts=np.zeros((n, 1, 17, 3), dtype=np.float32),
            ravel_players=np.zeros((n, 1, 6), dtype=np.float32),
        )
        evt = ActionEvent(
            video_id="usa-germany",
            event_id="evt_block_floor",
            start_ms=1050,
            end_ms=1450,
            action="block",
            confidence=0.9,
            team_side="near",
            player_number=None,
            status="confirmed",
            model_version="test-v1",
        )
        [actor] = resolve_primary_actors_for_events([evt], [trk_02], cache)
        self.assertEqual(actor.status, "unresolved")
        self.assertIsNone(actor.player_number)
