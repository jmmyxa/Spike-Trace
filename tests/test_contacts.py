from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from spiketrace.ball_pose import BallPoseSegmentCache, save_ball_pose_cache
from spiketrace.cli import build_parser, run_command
from spiketrace.contacts import (
    ContactDiscoveryConfig,
    discover_contacts,
    load_contacts_json,
    write_contacts_json,
)
from spiketrace.court import calibrate_court, save_court_calibration


def _make_simple_calibration():
    # Simple orthographic-like mapping: x_m in [0, 9] -> x_px in [460, 1460], y_m in [0, 18] -> y_px in [180, 900]
    world_pts = [(0.0, 0.0), (9.0, 0.0), (0.0, 18.0), (9.0, 18.0)]
    image_pts = [(460.0, 180.0), (1460.0, 180.0), (460.0, 900.0), (1460.0, 900.0)]
    return calibrate_court(
        world_pts, image_pts, match_id="synth-match", video_width=1920, video_height=1080
    )


class ContactDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = _make_simple_calibration()

    def test_pure_parabolic_flight_produces_zero_false_contacts(self) -> None:
        n = 45
        fps = 30.0
        ts = np.arange(n, dtype=np.float64) / fps
        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        # Pure gravity parabola matching g_norm = 0.50 -> 540 px/s^2 at H=1080
        g_px = 0.50 * 1080.0
        for i in range(n):
            t = ts[i] - 0.75
            bx = 960.0 + 300.0 * t
            by = 280.0 + 0.5 * g_px * (t ** 2)
            ball_v4c[i] = [bx, by, 0.85]

        # Place a near-court player right beneath the parabola apex
        pose_boxes = np.zeros((n, 4, 5), dtype=np.float32)
        pose_kpts = np.zeros((n, 4, 17, 3), dtype=np.float32)
        pose_boxes[:, 0] = [900.0, 260.0, 1020.0, 720.0, 0.90]  # feet at y=720 -> y_m=13.5 (near)

        cache = BallPoseSegmentCache(
            timestamps=ts,
            eff_fps=fps,
            pose_stride=1,
            video_width=1920,
            video_height=1080,
            ball_v4c=ball_v4c,
            ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32),
            pose_boxes=pose_boxes,
            pose_kpts=pose_kpts,
            ravel_players=np.zeros((n, 24, 6), dtype=np.float32),
        )
        contacts = discover_contacts(cache, self.cal, target_side="near")
        self.assertEqual(contacts, [])

    def test_detects_real_near_contact_and_rejects_sideline_spectator(self) -> None:
        n = 50
        fps = 30.0
        ts = np.arange(n, dtype=np.float64) / fps
        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        # Sharp V-bounce at frame 25 around (960, 520) -> strong upward impulse!
        for i in range(n):
            dt = (i - 25) / fps
            if i <= 25:
                bx = 960.0 + 120.0 * dt
                by = 520.0 + 600.0 * dt  # arriving downward (+600 px/s)
            else:
                bx = 960.0 + 200.0 * dt
                by = 520.0 - 750.0 * dt  # rebounding upward (-750 px/s)
            ball_v4c[i] = [bx, max(60.0, by), 0.90]

        pose_boxes = np.zeros((n, 4, 5), dtype=np.float32)
        pose_kpts = np.zeros((n, 4, 17, 3), dtype=np.float32)
        # Player 0 inside near court (x_m=4.5, y_m=13.5) right next to ball at frame 25
        pose_boxes[:, 0] = [900.0, 480.0, 1020.0, 720.0, 0.92]
        # Player 1 far outside sideline (x_px=1850 -> x_m=12.5)
        pose_boxes[:, 1] = [1800.0, 480.0, 1900.0, 720.0, 0.95]

        cache = BallPoseSegmentCache(
            timestamps=ts,
            eff_fps=fps,
            pose_stride=1,
            video_width=1920,
            video_height=1080,
            ball_v4c=ball_v4c,
            ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32),
            pose_boxes=pose_boxes,
            pose_kpts=pose_kpts,
            ravel_players=np.zeros((n, 24, 6), dtype=np.float32),
        )

        near_contacts = discover_contacts(cache, self.cal, target_side="near", rally_id="r-01")
        self.assertEqual(len(near_contacts), 1)
        c = near_contacts[0]
        self.assertLessEqual(abs(c.frame_index - 25), 2)
        self.assertEqual(c.team_side, "near")
        self.assertEqual(c.rally_id, "r-01")
        self.assertEqual(c.player_index, 0)

        # Far side should see 0 contacts
        far_contacts = discover_contacts(cache, self.cal, target_side="far")
        self.assertEqual(far_contacts, [])

        # JSON roundtrip + CLI detect-contacts
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            c_json = tmp_dir / "contacts.json"
            write_contacts_json(near_contacts, c_json)
            reloaded = load_contacts_json(c_json)
            self.assertEqual(len(reloaded), 1)
            self.assertAlmostEqual(reloaded[0].timestamp_seconds, c.timestamp_seconds, places=3)

            npz_path = save_ball_pose_cache(cache, tmp_dir / "cache.npz")
            cal_path = save_court_calibration(self.cal, tmp_dir / "court.json")
            cli_out = tmp_dir / "cli_contacts.json"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "detect-contacts",
                    str(npz_path),
                    str(cal_path),
                    str(cli_out),
                    "--target-side",
                    "near",
                    "--no-ravel-touch",
                ]
            )
            res = run_command(args)
            self.assertEqual(res["contact_count"], 1)

    def test_ravel_touch_corroboration_filters_untouched_near_pass(self) -> None:
        n = 50
        fps = 30.0
        ts = np.arange(n, dtype=np.float64) / fps
        ball_v4c = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            dt = (i - 25) / fps
            by = 520.0 + (600.0 * dt if i <= 25 else -750.0 * dt)
            ball_v4c[i] = [960.0 + 120.0 * dt, max(60.0, by), 0.90]
        pose_boxes = np.zeros((n, 2, 5), dtype=np.float32)
        pose_boxes[:, 0] = [900.0, 480.0, 1020.0, 720.0, 0.92]
        pose_kpts = np.zeros((n, 2, 17, 3), dtype=np.float32)

        # RAVEL present on court, but touch_prob is only 0.05 (below near threshold 0.45)
        ravel_low = np.zeros((n, 24, 6), dtype=np.float32)
        ravel_low[:, 0] = [900.0, 480.0, 1020.0, 720.0, 0.90, 0.05]
        cache_low = BallPoseSegmentCache(
            timestamps=ts, eff_fps=fps, pose_stride=1, video_width=1920, video_height=1080,
            ball_v4c=ball_v4c, ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32), pose_boxes=pose_boxes,
            pose_kpts=pose_kpts, ravel_players=ravel_low,
        )
        self.assertEqual(
            discover_contacts(cache_low, self.cal, target_side="near", config=ContactDiscoveryConfig()),
            [],
        )

        # Raise RAVEL touch_prob to 0.85 around frame 25 -> accepted!
        ravel_hi = ravel_low.copy()
        ravel_hi[24:27, 0, 5] = 0.85
        cache_hi = BallPoseSegmentCache(
            timestamps=ts, eff_fps=fps, pose_stride=1, video_width=1920, video_height=1080,
            ball_v4c=ball_v4c, ball_grid=np.zeros((n, 4), dtype=np.float32),
            ball_ravel=np.zeros((n, 3), dtype=np.float32), pose_boxes=pose_boxes,
            pose_kpts=pose_kpts, ravel_players=ravel_hi,
        )
        found = discover_contacts(cache_hi, self.cal, target_side="near")
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].ravel_touch_prob, 0.85, places=2)


if __name__ == "__main__":
    unittest.main()
