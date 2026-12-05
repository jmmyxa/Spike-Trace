from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from spiketrace.player_crop_classifier import (
    augment_player_crop_batch,
    load_player_crop_classifier,
    make_player_crop_box,
    predict_player_crop_proba,
    save_player_crop_classifier,
    train_player_crop_classifier,
)


class PlayerCropClassifierTests(unittest.TestCase):
    def test_make_player_crop_box_square_upward_bias_and_clamping(self) -> None:
        # Player centered at (960, 600) with height 200 -> side = 440, upward shift shifts center above 600
        x1, y1, x2, y2 = make_player_crop_box([900, 500, 1020, 700], 1920, 1080)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 1920)
        self.assertLessEqual(y2, 1080)
        self.assertEqual(x2 - x1, y2 - y1)
        self.assertLess(0.5 * (y1 + y2), 600.0)

        # Edge clamping near top-left corner
        cx1, cy1, cx2, cy2 = make_player_crop_box([0, 0, 50, 100], 1920, 1080)
        self.assertEqual(cx1, 0)
        self.assertEqual(cy1, 0)
        self.assertGreater(cx2, 100)
        self.assertGreater(cy2, 100)

    def test_augment_player_crop_batch_preserves_shape_and_range(self) -> None:
        x = torch.rand(4, 3, 8, 32, 32)
        aug = augment_player_crop_batch(x)
        self.assertEqual(aug.shape, x.shape)
        self.assertGreaterEqual(float(aug.min()), 0.0)
        self.assertLessEqual(float(aug.max()), 1.0)

    def test_train_save_load_and_predict_proba_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        clips = rng.integers(0, 255, size=(5, 4, 32, 32, 3), dtype=np.uint8)
        labels = ["serve", "underhand_pass", "set", "attack", "block"]
        bundle = train_player_crop_classifier(
            clips,
            labels,
            num_seeds=1,
            epochs=1,
            batch_size=5,
            pretrained=False,
            device="cpu",
        )
        probs = predict_player_crop_proba(bundle, clips, batch_size=5, device="cpu", use_hflip_tta=True)
        self.assertEqual(probs.shape, (5, 5))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-4))

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "player_crop.pt"
            save_player_crop_classifier(bundle, dst)
            reloaded = load_player_crop_classifier(dst)
            self.assertEqual(reloaded.labels, bundle.labels)
            self.assertEqual(reloaded.num_frames, 4)
            probs2 = predict_player_crop_proba(reloaded, clips, batch_size=5, device="cpu", use_hflip_tta=True)
            self.assertTrue(np.allclose(probs2, probs, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
