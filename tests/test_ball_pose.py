from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from spiketrace.ball_pose import (
    BallPoseSegmentCache,
    fuse_ball_tracks,
    load_ball_pose_cache,
    save_ball_pose_cache,
    smooth_ball_tracks,
)


class BallPoseTests(unittest.TestCase):
    def test_smooth_ball_tracks_filters_outliers_and_interpolates_short_gaps(self) -> None:
        xy = np.full((20, 2), np.nan, dtype=np.float32)
        for i in range(2, 14):
            xy[i] = [0.2 + 0.02 * i, 0.5 - 0.01 * i]
        # Drop 2 interior frames to verify linear interpolation
        xy[6] = np.nan
        xy[7] = np.nan
        # Inject an isolated far-away outlier at frame 18
        xy[18] = [0.95, 0.95]

        smoothed, tid = smooth_ball_tracks(xy, max_step_norm=0.075, max_gap_frames=4, min_track_points=6)
        self.assertGreaterEqual(int(tid[2]), 0)
        self.assertEqual(int(tid[6]), int(tid[2]))
        self.assertEqual(int(tid[7]), int(tid[2]))
        self.assertAlmostEqual(float(smoothed[6, 0]), 0.2 + 0.02 * 6, places=4)
        self.assertAlmostEqual(float(smoothed[7, 1]), 0.5 - 0.01 * 7, places=4)
        self.assertEqual(int(tid[18]), -1)
        self.assertTrue(np.isnan(smoothed[18, 0]))

    def test_fuse_ball_tracks_averages_agreeing_detectors(self) -> None:
        n = 12
        v4c = np.zeros((n, 3), dtype=np.float32)
        grid = np.zeros((n, 4), dtype=np.float32)
        for i in range(2, 10):
            v4c[i] = [400.0 + i * 20.0, 300.0, 0.70]
            grid[i] = [410.0 + i * 20.0, 304.0, 0.80, 10.0]
        # Single-detector fallback on frame 10
        v4c[10] = [400.0 + 10 * 20.0, 300.0, 0.65]

        xy, tid = fuse_ball_tracks(
            video_width=1000,
            video_height=1000,
            ball_v4c=v4c,
            ball_grid=grid,
            min_track_points=5,
        )
        self.assertGreaterEqual(int(tid[5]), 0)
        # Averaged between 500 and 510 -> 505 / 1000 = 0.505
        self.assertAlmostEqual(float(xy[5, 0]), 0.505, places=3)
        self.assertAlmostEqual(float(xy[5, 1]), 0.302, places=3)
        self.assertAlmostEqual(float(xy[10, 0]), 0.600, places=3)

    def test_ball_pose_cache_npz_roundtrip(self) -> None:
        cache = BallPoseSegmentCache(
            timestamps=np.linspace(10.0, 11.0, 10, dtype=np.float64),
            eff_fps=30.0,
            pose_stride=2,
            video_width=1920,
            video_height=1080,
            ball_v4c=np.ones((10, 3), dtype=np.float32),
            ball_grid=np.zeros((10, 4), dtype=np.float32),
            ball_ravel=np.zeros((10, 3), dtype=np.float32),
            pose_boxes=np.zeros((5, 16, 5), dtype=np.float32),
            pose_kpts=np.zeros((5, 16, 17, 3), dtype=np.float32),
            ravel_players=np.zeros((10, 24, 6), dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "seg.npz"
            save_ball_pose_cache(cache, dst)
            reloaded = load_ball_pose_cache(dst)
            self.assertEqual(reloaded.num_frames, 10)
            self.assertEqual(reloaded.video_width, 1920)
            self.assertEqual(reloaded.pose_stride, 2)
            self.assertTrue(np.allclose(reloaded.timestamps, cache.timestamps))
            self.assertTrue(np.allclose(reloaded.ball_v4c, cache.ball_v4c))


if __name__ == "__main__":
    unittest.main()
