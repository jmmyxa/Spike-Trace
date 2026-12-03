import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from spiketrace.cli import build_parser
from spiketrace.rally_truth_reviewer import (
    RallyTruthStore,
    dispatch_truth_request,
)


def _make_draft_fixture(root: Path) -> tuple[Path, Path]:
    video = root / "match.mp4"
    video.write_bytes(b"0123456789ABCDEF")
    sha = hashlib.sha256(video.read_bytes()).hexdigest()
    draft = root / "truth-draft.json"
    payload = {
        "format_version": 1,
        "state": "draft",
        "video": {
            "match_id": "socal-test",
            "video_path": "match.mp4",
            "sha256": sha,
            "metadata": {
                "path": str(video),
                "fps": 30.0,
                "frame_count": 3000,
                "width": 1920,
                "height": 1080,
                "duration_seconds": 100.0,
            },
        },
        "set_intervals": [{"set_index": 1, "start_seconds": 0.0, "end_seconds": 100.0}],
        "side_intervals": [
            {
                "segment_id": "set-01-near",
                "set_index": 1,
                "start_seconds": 0.0,
                "end_seconds": 100.0,
                "team_side": "near",
                "crop": [0, 435, 1920, 1080],
            }
        ],
        "coverage": [
            {
                "segment_id": "r1-1",
                "source_segment_id": "r1",
                "set_index": 1,
                "rally_id": "r1",
                "start_seconds": 10.0,
                "end_seconds": 20.0,
                "status": "rally",
                "team_side": "near",
                "crop": [0, 435, 1920, 1080],
                "buffer_before_seconds": 0.0,
                "buffer_after_seconds": 0.0,
                "boundary_source": "manual",
                "coverage_confirmed": False,
                "all_c2_actions_checked": False,
                "no_c2_action": None,
            },
            {
                "segment_id": "r2-2",
                "source_segment_id": "r2",
                "set_index": 1,
                "rally_id": "r2",
                "start_seconds": 30.0,
                "end_seconds": 40.0,
                "status": "rally",
                "team_side": "near",
                "crop": [0, 435, 1920, 1080],
                "buffer_before_seconds": 0.0,
                "buffer_after_seconds": 0.0,
                "boundary_source": "manual",
                "coverage_confirmed": False,
                "all_c2_actions_checked": False,
                "no_c2_action": None,
            },
            {
                "segment_id": "r3-3",
                "source_segment_id": "r3",
                "set_index": 1,
                "rally_id": "r3",
                "start_seconds": 50.0,
                "end_seconds": 60.0,
                "status": "rally",
                "team_side": "near",
                "crop": [0, 435, 1920, 1080],
                "buffer_before_seconds": 0.0,
                "buffer_after_seconds": 0.0,
                "boundary_source": "manual",
                "coverage_confirmed": False,
                "all_c2_actions_checked": False,
                "no_c2_action": None,
            },
        ],
        "actions": [],
        "visibility_events": [],
        "annotation": {"annotation_version": "truth-v1", "code_sha": "test"},
        "integrity": {"locked_sha256": None, "csv_sha256": None},
    }
    draft.write_text(json.dumps(payload), encoding="utf-8")
    return video, draft


class RallyTruthReviewerTests(unittest.TestCase):
    def test_end_to_end_annotation_passes_strict_validation_truth_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, draft = _make_draft_fixture(root)
            store = RallyTruthStore.load(draft)

            # Initially fails validation because rallies are unconfirmed
            self.assertFalse(store.validate_draft()["ok"])

            # Stamp two actions at same timestamp -> second shifts cleanly to +1s
            a1 = store.add_action(rally_id="r1", label="receive", timestamp_seconds=12.4)
            a2 = store.add_action(rally_id="r1", label="set", timestamp_seconds=12.8)
            a3 = store.add_action(rally_id="r1", label="free_ball", timestamp_seconds=15.1)
            self.assertEqual((a1["start_seconds"], a1["end_seconds"]), (12, 13))
            self.assertEqual((a2["start_seconds"], a2["end_seconds"]), (13, 14))
            self.assertEqual(a3["projected_label"], "background")

            # Add visibility interval on r1
            vis = store.add_visibility_event(
                rally_id="r1",
                kind="fully_occluded",
                start_seconds=16.0,
                end_seconds=18.0,
            )
            self.assertEqual(vis["kind"], "fully_occluded")

            # Confirm all 3 rallies with different conclusions
            store.set_rally_conclusion(rally_id="r1", conclusion="normal_rally")
            store.set_rally_conclusion(rally_id="r2", conclusion="zero_touch")
            store.set_rally_conclusion(rally_id="r3", conclusion="non_rally")

            # Reload from disk and verify strict validation_truth gate passes!
            reloaded = RallyTruthStore.load(draft)
            validation = reloaded.validate_draft()
            self.assertTrue(validation["ok"], validation)
            self.assertEqual(validation["coverage_segments"], 3)
            self.assertEqual(validation["visible_actions"], 3)
            self.assertEqual(validation["visibility_events"], 1)

            # Deleting an action and refusing empty normal_rally confirmation
            reloaded.delete_action(a3["action_ref"])
            self.assertEqual(reloaded.snapshot()["summary"]["total_actions"], 2)
            with self.assertRaises(ValueError):
                reloaded.set_rally_conclusion(rally_id="r2", conclusion="normal_rally")
            with self.assertRaises(ValueError):
                reloaded.set_rally_bounds(rally_id="r1", start_seconds=15.0, end_seconds=20.0)

    def test_http_dispatch_and_cli_parser(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, draft = _make_draft_fixture(root)
            store = RallyTruthStore.load(draft)

            status, _, html = dispatch_truth_request(store, "GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("36 回合真值标注", html.decode("utf-8"))

            status, headers, data = dispatch_truth_request(
                store, "GET", "/video", headers={"Range": "bytes=4-7"}
            )
            self.assertEqual(status, 206)
            self.assertEqual(headers["Content-Range"], "bytes 4-7/16")
            self.assertEqual(data, b"4567")

            status, _, body = dispatch_truth_request(
                store,
                "POST",
                "/api/action/add",
                body=json.dumps(
                    {"rally_id": "r1", "label": "attack", "timestamp_seconds": 14.2}
                ).encode("utf-8"),
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["action"]["label"], "attack")

            status, _, body = dispatch_truth_request(store, "POST", "/api/validate")
            self.assertEqual(status, 200)
            self.assertFalse(json.loads(body)["ok"])

            args = build_parser().parse_args(
                [
                    "review-truth-web",
                    str(draft),
                    "--port",
                    "8766",
                    "--no-browser",
                ]
            )
            self.assertEqual(args.command, "review-truth-web")
            self.assertEqual(args.port, 8766)
            self.assertTrue(args.no_browser)


if __name__ == "__main__":
    unittest.main()
