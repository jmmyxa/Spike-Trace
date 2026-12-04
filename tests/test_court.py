from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spiketrace.cli import build_parser, run_command
from spiketrace.court import (
    COURT_NET_Y_METERS,
    calibrate_court,
    compute_homography,
    load_court_calibration,
    parse_point_pairs,
    render_court_overlay,
    save_court_calibration,
)


class CourtCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world_pts = [(0.0, 0.0), (9.0, 0.0), (0.0, 12.0), (9.0, 12.0)]
        self.image_pts = [(526.0, 487.0), (1060.0, 471.0), (296.0, 652.0), (1435.0, 612.0)]

    def test_homography_roundtrip_and_side_classification(self) -> None:
        cal = calibrate_court(
            self.world_pts,
            self.image_pts,
            match_id="socal-test",
            video_width=1920,
            video_height=1080,
        )
        for (wx, wy), (ix, iy) in zip(self.world_pts, self.image_pts, strict=True):
            px, py = cal.court_to_image(wx, wy)
            self.assertAlmostEqual(px, ix, places=2)
            self.assertAlmostEqual(py, iy, places=2)
            rx, ry = cal.image_to_court(ix, iy)
            self.assertAlmostEqual(rx, wx, places=3)
            self.assertAlmostEqual(ry, wy, places=3)

        self.assertEqual(cal.classify_side(13.5), "near")
        self.assertEqual(cal.classify_side(4.5), "far")
        self.assertAlmostEqual(cal.distance_from_net(COURT_NET_Y_METERS + 3.0), 3.0)
        self.assertTrue(cal.is_in_playable_zone(4.5, 19.0))
        self.assertFalse(cal.is_in_playable_zone(13.5, 12.0))
        self.assertFalse(cal.is_in_playable_zone(-4.0, 12.0))

    def test_rejects_degenerate_points(self) -> None:
        with self.assertRaises(ValueError):
            compute_homography([(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (2, 0)])
        collinear = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (9.0, 0.0)]
        with self.assertRaises(ValueError):
            compute_homography(collinear, self.image_pts)

    def test_parse_point_pairs_and_json_roundtrip(self) -> None:
        parsed = parse_point_pairs("526,487; 1060,471; 296,652; 1435,612")
        self.assertEqual(parsed, self.image_pts)
        with self.assertRaises(ValueError):
            parse_point_pairs("1,2;3,4;5,6")

        cal = calibrate_court(
            self.world_pts,
            self.image_pts,
            match_id="socal-test",
            video_width=1920,
            video_height=1080,
        )
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "court.json"
            save_court_calibration(cal, dst)
            reloaded = load_court_calibration(dst)
            self.assertEqual(reloaded.match_id, "socal-test")
            self.assertEqual(reloaded.video_width, 1920)
            rx, ry = reloaded.image_to_court(296.0, 652.0)
            self.assertAlmostEqual(rx, 0.0, places=3)
            self.assertAlmostEqual(ry, 12.0, places=3)

    def test_render_overlay_and_cli_calibrate_court(self) -> None:
        cal = calibrate_court(
            self.world_pts,
            self.image_pts,
            match_id="cli-test",
            video_width=1920,
            video_height=1080,
        )
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        overlay = render_court_overlay(blank, cal)
        self.assertEqual(overlay.shape, blank.shape)
        self.assertGreater(int(overlay.sum()), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "cal.json"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "calibrate-court",
                    "--match-id",
                    "cli-test",
                    "--video-width",
                    "1920",
                    "--video-height",
                    "1080",
                    "--world-points",
                    "0,0;9,0;0,12;9,12",
                    "--image-points",
                    "526,487;1060,471;296,652;1435,612",
                    "--output",
                    str(out_json),
                ]
            )
            res = run_command(args)
            self.assertEqual(res["match_id"], "cli-test")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["format_version"], 1)


if __name__ == "__main__":
    unittest.main()
