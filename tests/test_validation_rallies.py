import inspect
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from spiketrace import validation_rallies
from spiketrace.domain import VideoMetadata
from spiketrace.errors import ValidationError, VideoError
from spiketrace.validation_contract import (
    ValidationVideoBinding,
    canonical_json_bytes,
    sha256_file,
)
from spiketrace.validation_rallies import (
    RallyDetectionSettings,
    apply_side_map,
    build_stratified_match_blocks,
    complete_coverage,
    detect_rally_candidates,
    fixed_camera_rally_settings,
    load_rally_queue,
    split_candidate_intervals,
    validate_rally_queue,
    write_rally_proxies,
    write_rally_queue,
)


def _write_motion_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (16, 12))
    if not writer.isOpened():
        raise RuntimeError("Could not create motion test video")
    try:
        for index in range(20):
            value = 255 if index in {2, 3, 10} else 0
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


class RallyQueueTests(unittest.TestCase):
    def setUp(self):
        self.metadata = VideoMetadata(Path("fixture.avi"), 10.0, 120, 1920, 1080, 12.0)
        self.binding = ValidationVideoBinding("m", Path("fixture.avi"), Path("."), "fixture.avi", "a" * 64, self.metadata)

    def test_complete_coverage_and_overlap_validation(self):
        segments = complete_coverage(((2.0, 5.0), (8.0, 10.0)), duration_seconds=12.0, binding=self.binding)
        validate_rally_queue(segments, binding=self.binding, require_complete=True)
        self.assertEqual([(s.start_seconds, s.end_seconds) for s in segments], [(0.0, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 10.0), (10.0, 12.0)])
        self.assertEqual(segments[0].status, "non_rally")
        with self.assertRaisesRegex(ValidationError, "overlap"):
            validate_rally_queue((*segments[:2], replace(segments[2], start_seconds=4.5)), binding=self.binding)

    def test_complete_coverage_can_start_at_match_start(self):
        self.assertIn("start_seconds", inspect.signature(complete_coverage).parameters)
        segments = complete_coverage(
            ((5.0, 8.0),),
            start_seconds=4.0,
            duration_seconds=12.0,
            binding=self.binding,
        )
        self.assertEqual(
            [(segment.start_seconds, segment.end_seconds) for segment in segments],
            [(4.0, 5.0), (5.0, 8.0), (8.0, 12.0)],
        )

    def test_split_candidate_intervals_at_set_boundaries(self):
        self.assertEqual(
            split_candidate_intervals(((2.0, 10.0),), boundaries=(6.0,)),
            ((2.0, 6.0), (6.0, 10.0)),
        )

    def test_clip_candidate_intervals_excludes_pregame(self):
        clip = getattr(validation_rallies, "clip_candidate_intervals", None)
        self.assertIsNotNone(clip)
        self.assertEqual(
            clip(((2.0, 5.0), (8.0, 10.0)), start_seconds=4.0, end_seconds=9.0),
            ((4.0, 5.0), (8.0, 9.0)),
        )

    def test_side_switch_splits_candidate(self):
        segments = complete_coverage(((2.0, 10.0),), duration_seconds=12.0, binding=self.binding)
        mapped = apply_side_map(segments, set_intervals=[{"set_index": 5, "start_seconds": 1.0, "end_seconds": 12.0}], side_intervals=[{"segment_id": "pre", "set_index": 5, "start_seconds": 1.0, "end_seconds": 6.0, "team_side": "near", "crop": [0, 500, 1920, 1080]}, {"segment_id": "post", "set_index": 5, "start_seconds": 6.0, "end_seconds": 12.0, "team_side": "far", "crop": [0, 0, 1920, 580]}], metadata=self.metadata)
        rallies = [s for s in mapped if s.status == "rally"]
        self.assertEqual([(s.start_seconds, s.end_seconds) for s in rallies], [(2.0, 6.0), (6.0, 10.0)])
        self.assertEqual(rallies[0].team_side, "near")
        self.assertEqual(rallies[1].source_segment_id, rallies[0].source_segment_id)

    def test_stratified_subset_selects_twelve_per_set_deterministically_and_keeps_split_rallies(self):
        select_subset = getattr(validation_rallies, "select_stratified_rally_subset", None)
        self.assertIsNotNone(select_subset)
        segments = []
        for set_index in (1, 2, 3):
            for rally_index in range(13):
                rally_id = f"s{set_index}-r{rally_index:02d}"
                start = float(set_index * 100 + rally_index * 2)
                segments.append(
                    validation_rallies.RallySegment(
                        f"{rally_id}-a", None, set_index, rally_id, start, start + 1.0,
                        "rally", "near", None, 0, 0, "manual", False, False, None,
                    )
                )
                if rally_id == "s2-r00":
                    segments.append(replace(segments[-1], segment_id=f"{rally_id}-b", start_seconds=start + 1.0, end_seconds=start + 1.5))

        first = select_subset(tuple(segments), per_set=12)
        second = select_subset(tuple(segments), per_set=12)

        self.assertEqual(first, second)
        selected_ids = {segment.rally_id for segment in first}
        self.assertEqual({set_index: len({segment.rally_id for segment in first if segment.set_index == set_index}) for set_index in (1, 2, 3)}, {1: 12, 2: 12, 3: 12})
        self.assertIn("s1-r00", selected_ids)
        self.assertIn("s1-r12", selected_ids)
        self.assertEqual([segment.segment_id for segment in first if segment.rally_id == "s2-r00"], ["s2-r00-a", "s2-r00-b"])

    def test_require_complete_rejects_internal_gap(self):
        segments = complete_coverage(((2.0, 3.0),), duration_seconds=12.0, binding=self.binding)
        with self.assertRaisesRegex(ValidationError, "incomplete"):
            validate_rally_queue((segments[0], segments[1], replace(segments[2], start_seconds=3.5)), binding=self.binding, require_complete=True)

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValidationError):
            complete_coverage(((0.0, 1.0),), duration_seconds=float("nan"), binding=self.binding)

    def test_proxy_requires_explicit_binding(self):
        with self.assertRaises(ValidationError):
            write_rally_proxies((), tempfile.mkdtemp(), repo_root=Path("."))

    def test_nonfinite_candidate_rejected(self):
        with self.assertRaises(ValidationError):
            complete_coverage(((float("nan"), 2.0),), duration_seconds=12.0, binding=self.binding)

    def test_malformed_candidate_shape_rejected(self):
        for candidates in (("bad",), ((1.0, 2.0, 3.0),)):
            with self.subTest(candidates=candidates), self.assertRaises(ValidationError):
                complete_coverage(candidates, duration_seconds=12.0, binding=self.binding)

    def test_motion_candidates_are_deterministic_and_clamped(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "motion.avi"
            _write_motion_video(source)
            settings = RallyDetectionSettings(
                sample_seconds=0.5,
                motion_threshold=20.0,
                dead_ball_seconds=1.0,
                merge_gap_seconds=0.25,
                buffer_before_seconds=3.0,
                buffer_after_seconds=3.0,
            )
            first = detect_rally_candidates(source, settings=settings)
            second = detect_rally_candidates(source, settings=settings)
            self.assertEqual(first, second)
            self.assertTrue(first)
            self.assertGreaterEqual(first[0][0], 0.0)
            self.assertLessEqual(first[-1][1], 10.0)

    def test_dead_ball_merging_precedes_buffer_expansion(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "motion.avi"
            _write_motion_video(source)
            separated = detect_rally_candidates(
                source,
                settings=RallyDetectionSettings(
                    sample_seconds=0.5,
                    motion_threshold=20.0,
                    dead_ball_seconds=1.0,
                    merge_gap_seconds=0.25,
                    buffer_before_seconds=3.0,
                    buffer_after_seconds=3.0,
                ),
            )
            merged = detect_rally_candidates(
                source,
                settings=RallyDetectionSettings(
                    sample_seconds=0.5,
                    motion_threshold=20.0,
                    dead_ball_seconds=3.0,
                    merge_gap_seconds=0.25,
                    buffer_before_seconds=3.0,
                    buffer_after_seconds=3.0,
                ),
            )
            self.assertEqual(len(separated), 2)
            self.assertEqual(len(merged), 1)

    def test_detection_rejects_malformed_settings(self):
        invalid = [
            RallyDetectionSettings(sample_seconds=0.0),
            RallyDetectionSettings(motion_threshold=float("nan")),
            RallyDetectionSettings(dead_ball_seconds=float("inf")),
            RallyDetectionSettings(buffer_after_seconds=-1.0),
            RallyDetectionSettings(sample_seconds=True),
        ]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                detect_rally_candidates("missing.avi", settings=settings)

    def test_side_map_rejects_noninteger_and_malformed_crops(self):
        segment = complete_coverage(((2.0, 4.0),), duration_seconds=12.0, binding=self.binding)
        base_set = [{"set_index": 1, "start_seconds": 0.0, "end_seconds": 12.0}]
        for crop in ([0.5, 0, 100, 100], [0, 0, 100], [0, 0, "100", 100], "bad"):
            with self.subTest(crop=crop), self.assertRaises(ValidationError):
                apply_side_map(
                    segment,
                    set_intervals=base_set,
                    side_intervals=[{"set_index": 1, "start_seconds": 0.0, "end_seconds": 12.0, "team_side": "near", "crop": crop}],
                    metadata=self.metadata,
                )

    def test_side_map_rejects_missing_or_nonfinite_interval_fields(self):
        segment = complete_coverage(((2.0, 4.0),), duration_seconds=12.0, binding=self.binding)
        with self.assertRaises(ValidationError):
            apply_side_map(segment, set_intervals=[{"set_index": 1, "start_seconds": 0.0}], side_intervals=[], metadata=self.metadata)
        with self.assertRaises(ValidationError):
                apply_side_map(segment, set_intervals=[{"set_index": 1, "start_seconds": 0.0, "end_seconds": 12.0}], side_intervals=[{"set_index": 1, "start_seconds": float("nan"), "end_seconds": 12.0, "team_side": "near", "crop": [0, 0, 100, 100]}], metadata=self.metadata)

    def test_side_map_rejects_uncovered_rally_gaps(self):
        segment = complete_coverage(((2.0, 10.0),), duration_seconds=12.0, binding=self.binding)
        set_intervals = [{"set_index": 1, "start_seconds": 0.0, "end_seconds": 12.0}]
        with self.assertRaisesRegex(ValidationError, "do not cover"):
            apply_side_map(
                segment,
                set_intervals=set_intervals,
                side_intervals=[
                    {"set_index": 1, "start_seconds": 3.0, "end_seconds": 10.0, "team_side": "near", "crop": [0, 0, 100, 100]}
                ],
                metadata=self.metadata,
            )

    def test_queue_round_trip_and_no_overwrite(self):
        segments = complete_coverage(((2.0, 5.0),), duration_seconds=12.0, binding=self.binding)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "queue.json"
            write_rally_queue(path, binding=self.binding, segments=segments, set_intervals=[], side_intervals=[], settings=RallyDetectionSettings(), code_sha="abc")
            self.assertEqual(load_rally_queue(path, binding=self.binding), segments)
            with self.assertRaises(ValidationError):
                write_rally_queue(path, binding=self.binding, segments=segments, set_intervals=[], side_intervals=[], settings=RallyDetectionSettings(), code_sha="abc")

    def test_queue_rejects_non_integer_format_version(self):
        segments = complete_coverage(((2.0, 5.0),), duration_seconds=12.0, binding=self.binding)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "queue.json"
            write_rally_queue(
                path,
                binding=self.binding,
                segments=segments,
                set_intervals=[],
                side_intervals=[],
                settings=RallyDetectionSettings(),
                code_sha="abc",
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            for version in (True, 2, 1.0, "1"):
                payload["format_version"] = version
                path.write_bytes(canonical_json_bytes(payload))
                with self.subTest(version=version), self.assertRaises(ValidationError):
                    load_rally_queue(path, binding=self.binding)

    def test_queue_rejects_binding_metadata_and_shape_tampering(self):
        segments = complete_coverage(((2.0, 5.0),), duration_seconds=12.0, binding=self.binding)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "queue.json"
            write_rally_queue(path, binding=self.binding, segments=segments, set_intervals=[], side_intervals=[], settings=RallyDetectionSettings(), code_sha="abc")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["binding"]["metadata"]["width"] = 999
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_rally_queue(path, binding=self.binding)
            payload["binding"]["metadata"] = self.binding.metadata.to_dict()
            payload["segments"][0]["crop"] = [0, 1, 2]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_rally_queue(path, binding=self.binding)
            payload["segments"][0]["crop"] = None
            payload["segments"][0]["start_seconds"] = float("nan")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_rally_queue(path, binding=self.binding)

    def test_proxy_manifest_metadata_and_decode_failure_rollback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "fixture.avi"
            _write_motion_video(source)
            metadata = VideoMetadata(source, 2.0, 20, 16, 12, 10.0)
            binding = ValidationVideoBinding("m", source, root, "fixture.avi", sha256_file(source), metadata)
            segment = replace(complete_coverage(((1.0, 2.0),), duration_seconds=10.0, binding=binding)[1], status="pending")
            output = root / "proxies"
            with patch("spiketrace.validation_rallies.write_proxy_video") as writer:
                writer.side_effect = lambda _source, destination, *_args, **_kwargs: destination.write_bytes(b"proxy")
                manifest = write_rally_proxies((segment,), output, video_root=root, repo_root=root, binding=binding)
            self.assertEqual(manifest["proxies"][0]["start_seconds"], 1.0)
            self.assertEqual(len(manifest["proxies"][0]["sha256"]), 64)
            self.assertTrue((output / "proxy-manifest.json").is_file())
            failed = root / "failed"
            with patch("spiketrace.validation_rallies.write_proxy_video", side_effect=VideoError("decode failed")), self.assertRaises(VideoError):
                write_rally_proxies((segment,), failed, video_root=root, repo_root=root, binding=binding)
            self.assertFalse(failed.exists())

    def test_proxy_rejects_same_path_source_with_changed_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "fixture.avi"
            _write_motion_video(source)
            metadata = VideoMetadata(source, 2.0, 20, 16, 12, 10.0)
            binding = ValidationVideoBinding("m", source, root, "fixture.avi", sha256_file(source), metadata)
            segment = replace(complete_coverage(((1.0, 2.0),), duration_seconds=10.0, binding=binding)[1], status="pending")
            source.write_bytes(b"replacement source")
            output = root / "proxies"

            with patch("spiketrace.validation_rallies.write_proxy_video") as writer:
                writer.side_effect = lambda _source, destination, *_args, **_kwargs: destination.write_bytes(b"proxy")
                with self.assertRaises(ValidationError):
                    write_rally_proxies((segment,), output, video_root=root, repo_root=root, binding=binding)

            writer.assert_not_called()
            self.assertFalse(output.exists())

    def test_proxy_rejects_binding_root_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "fixture.avi"
            _write_motion_video(source)
            metadata = VideoMetadata(source, 2.0, 20, 16, 12, 10.0)
            binding = ValidationVideoBinding("m", source, root, "fixture.avi", "a" * 64, metadata)
            with self.assertRaises(ValidationError):
                write_rally_proxies((), root / "proxies", video_root=root / "other", repo_root=root, binding=binding)

    def test_proxy_preserves_preexisting_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "proxies"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("prior", encoding="utf-8")
            with self.assertRaises(ValidationError):
                write_rally_proxies((), output, repo_root=root, binding=self.binding)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "prior")

    def test_bandpass_and_roi_reject_lens_walkby_and_edge_motion(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "bandpass.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (32, 24))
            try:
                for i in range(16):
                    frame = np.zeros((24, 32, 3), dtype=np.uint8)
                    if 2 <= i <= 5:
                        # Moderate court motion in center ROI (diff ~ 5-15)
                        val = 30 if i % 2 == 0 else 10
                        frame[6:18, 6:26] = val
                    elif 10 <= i <= 13:
                        # Huge full-frame flash / lens walk-by (diff >> 50)
                        frame[:, :] = 240 if i % 2 == 0 else 0
                    writer.write(frame)
            finally:
                writer.release()

            settings = RallyDetectionSettings(
                sample_seconds=0.5,
                motion_threshold=3.0,
                max_motion_threshold=40.0,
                dead_ball_seconds=1.0,
                merge_gap_seconds=0.5,
                buffer_before_seconds=0.25,
                buffer_after_seconds=0.25,
                roi=(4, 4, 28, 20),
            )
            candidates = detect_rally_candidates(source, settings=settings)
            self.assertEqual(len(candidates), 1)
            self.assertLess(candidates[0][1], 4.5)

            fixed = fixed_camera_rally_settings(1920, 1080)
            self.assertIsNotNone(fixed.max_motion_threshold)
            self.assertIsNotNone(fixed.roi)
            self.assertLess(fixed.motion_threshold, float(fixed.max_motion_threshold))

    def test_build_stratified_match_blocks_creates_two_per_set(self):
        metadata = VideoMetadata(Path("m.mp4"), 60.0, 300000, 1920, 1080, 5000.0)
        set_intervals = [
            {"set_index": 1, "start_seconds": 560.0, "end_seconds": 1809.0},
            {"set_index": 2, "start_seconds": 1809.0, "end_seconds": 3729.0},
            {"set_index": 3, "start_seconds": 3729.0, "end_seconds": 4910.0},
        ]
        side_intervals = [
            {"segment_id": "s1", "set_index": 1, "start_seconds": 560.0, "end_seconds": 1809.0, "team_side": "near", "crop": [0, 435, 1920, 1080]},
            {"segment_id": "s2", "set_index": 2, "start_seconds": 1809.0, "end_seconds": 3729.0, "team_side": "far", "crop": [0, 0, 1920, 645]},
            {"segment_id": "s3", "set_index": 3, "start_seconds": 3729.0, "end_seconds": 4910.0, "team_side": "near", "crop": [0, 435, 1920, 1080]},
        ]
        blocks = build_stratified_match_blocks(
            set_intervals, side_intervals, metadata=metadata, blocks_per_set=2, block_seconds=60.0
        )
        self.assertEqual(len(blocks), 6)
        self.assertEqual([b.set_index for b in blocks], [1, 1, 2, 2, 3, 3])
        self.assertEqual([b.team_side for b in blocks], ["near", "near", "far", "far", "near", "near"])
        self.assertTrue(all(abs((b.end_seconds - b.start_seconds) - 60.0) < 1e-6 for b in blocks))


if __name__ == "__main__":
    unittest.main()
