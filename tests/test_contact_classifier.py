from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spiketrace.ball_pose import BallPoseSegmentCache, save_ball_pose_cache
from spiketrace.cli import build_parser, run_command
from spiketrace.contact_classifier import (
    CONTACT_ACTION_LABELS,
    CONTACT_FEATURE_DIM,
    classify_contacts_to_events,
    extract_contact_features,
    load_contact_classifier,
    save_contact_classifier,
    train_contact_classifier,
)
from spiketrace.contacts import BallContact, write_contacts_json
from spiketrace.court import calibrate_court, save_court_calibration


def _simple_cal():
    world_pts = [(0.0, 0.0), (9.0, 0.0), (0.0, 18.0), (9.0, 18.0)]
    image_pts = [(460.0, 180.0), (1460.0, 180.0), (460.0, 900.0), (1460.0, 900.0)]
    return calibrate_court(
        world_pts, image_pts, match_id="clf-test", video_width=1920, video_height=1080
    )


class ContactClassifierTests(unittest.TestCase):
    def test_extract_contact_features_shape_and_court_zone_flags(self) -> None:
        cal = _simple_cal()
        xy = np.full((36, 2), np.nan, dtype=np.float32)
        tid = np.zeros(36, dtype=np.int32)
        for i in range(36):
            xy[i] = [0.5, 0.7 - 0.005 * abs(i - 18)]

        pose_boxes = np.zeros((12, 2, 5), dtype=np.float32)
        pose_kpts = np.zeros((12, 2, 17, 3), dtype=np.float32)
        # Near baseline server: feet at y_px=900 -> y_m=18.0 -> dist_from_net=9.0m (>= 7.8m serve zone!)
        pose_boxes[:, 0] = [900.0, 700.0, 1020.0, 900.0, 0.90]
        feat_near_serve = extract_contact_features(
            xy, tid, pose_boxes, pose_kpts,
            video_width=1920, video_height=1080, calibration=cal, team_side="near",
        )
        self.assertEqual(feat_near_serve.shape, (CONTACT_FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(feat_near_serve)))
        self.assertEqual(float(feat_near_serve[18]), 1.0)  # serve_zone flag
        self.assertEqual(float(feat_near_serve[19]), 0.0)  # net_zone flag

        # Far net blocker: feet at y_px=520 -> y_m=8.5 -> dist_from_net=0.5m (<= 2.2m net zone!)
        pose_boxes_far = np.zeros((12, 2, 5), dtype=np.float32)
        pose_boxes_far[:, 0] = [900.0, 340.0, 1020.0, 520.0, 0.90]
        xy_far = np.full((36, 2), [0.5, 0.32], dtype=np.float32)
        feat_far_block = extract_contact_features(
            xy_far, tid, pose_boxes_far, pose_kpts,
            video_width=1920, video_height=1080, calibration=cal, team_side="far",
        )
        self.assertEqual(float(feat_far_block[18]), 0.0)  # not serve zone
        self.assertEqual(float(feat_far_block[19]), 1.0)  # net zone!

    def test_train_save_load_and_predict_contacts_end_to_end(self) -> None:
        rng = np.random.default_rng(42)
        features_list = []
        labels_list = []
        for cls_idx, label in enumerate(CONTACT_ACTION_LABELS):
            center = np.zeros(CONTACT_FEATURE_DIM, dtype=np.float32)
            center[cls_idx * 4 : cls_idx * 4 + 4] = 3.0
            for _ in range(12):
                features_list.append(center + rng.normal(0.0, 0.25, size=CONTACT_FEATURE_DIM).astype(np.float32))
                labels_list.append(label)
        x_mat = np.stack(features_list, axis=0)

        bundle = train_contact_classifier(
            x_mat,
            labels_list,
            class_labels=CONTACT_ACTION_LABELS,
            hidden_dim=16,
            num_seeds=2,
            epochs=80,
        )
        probs = bundle.predict_proba(x_mat)
        self.assertEqual(probs.shape, (len(x_mat), len(CONTACT_ACTION_LABELS)))
        preds = [CONTACT_ACTION_LABELS[int(i)] for i in probs.argmax(axis=1)]
        acc = sum(p == t for p, t in zip(preds, labels_list, strict=True)) / len(labels_list)
        self.assertGreaterEqual(acc, 0.95)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt = save_contact_classifier(bundle, tmp_dir / "contact_clf.pt")
            reloaded = load_contact_classifier(ckpt)
            self.assertTrue(np.allclose(reloaded.predict_proba(x_mat), probs, atol=1e-5))

            # End-to-end classify_contacts_to_events + CLI predict-contacts
            cal = _simple_cal()
            n = 60
            ts = np.arange(n, dtype=np.float64) / 30.0
            ball_v4c = np.zeros((n, 3), dtype=np.float32)
            ball_v4c[:, 0] = 960.0
            ball_v4c[:, 1] = 520.0
            ball_v4c[:, 2] = 0.85
            pose_boxes = np.zeros((n // 2, 2, 5), dtype=np.float32)
            pose_boxes[:, 0] = [900.0, 480.0, 1020.0, 720.0, 0.90]
            cache = BallPoseSegmentCache(
                timestamps=ts, eff_fps=30.0, pose_stride=2, video_width=1920, video_height=1080,
                ball_v4c=ball_v4c, ball_grid=np.zeros((n, 4), dtype=np.float32),
                ball_ravel=np.zeros((n, 3), dtype=np.float32), pose_boxes=pose_boxes,
                pose_kpts=np.zeros((n // 2, 2, 17, 3), dtype=np.float32),
                ravel_players=np.zeros((n, 24, 6), dtype=np.float32),
            )
            contacts = [
                BallContact(
                    frame_index=30,
                    timestamp_seconds=1.0,
                    team_side="near",
                    score=1.2,
                    dv_px_per_sec=700.0,
                    ball_speed_px_per_sec=500.0,
                    ravel_touch_prob=0.80,
                    ball_player_dist_norm=0.25,
                    ball_xy=(960.0, 520.0),
                    player_bbox_xyxy=(900.0, 480.0, 1020.0, 720.0),
                    player_court_xy=(4.5, 13.5),
                    player_index=0,
                    ball_track_id=0,
                )
            ]
            events, sm_res = classify_contacts_to_events(
                contacts, cache, cal, reloaded, video_id="vid-1"
            )
            self.assertEqual(len(events), 1)
            self.assertIsNotNone(sm_res)
            self.assertNotEqual(events[0].action, "underhand_pass")  # projected by state machine if pass

            c_path = write_contacts_json(contacts, tmp_dir / "contacts.json")
            npz_path = save_ball_pose_cache(cache, tmp_dir / "cache.npz")
            cal_path = save_court_calibration(cal, tmp_dir / "court.json")
            out_dir = tmp_dir / "preds"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "predict-contacts",
                    str(c_path),
                    str(npz_path),
                    str(cal_path),
                    str(ckpt),
                    str(out_dir),
                    "--video-id",
                    "vid-1",
                ]
            )
            res = run_command(args)
            self.assertEqual(res["event_count"], 1)
            ev_payload = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
            self.assertEqual(ev_payload["event_count"], 1)
            self.assertTrue((out_dir / "events.csv").is_file())


if __name__ == "__main__":
    unittest.main()
