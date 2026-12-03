import json
import tempfile
import unittest
from pathlib import Path

from spiketrace.cli import build_parser, run_command
from spiketrace.domain import ActionEvent
from spiketrace.metrics import (
    classification_metrics,
    evaluate_events_against_manifest,
    event_level_metrics,
    temporal_iou,
)


class ClassificationMetricsTests(unittest.TestCase):
    def test_computes_confusion_and_scores(self):
        metrics = classification_metrics(
            targets=[0, 0, 1, 1],
            predictions=[0, 1, 1, 1],
            labels=["background", "serve"],
        )

        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["confusion_matrix"]["values"], [[1, 1], [0, 2]])
        self.assertEqual(metrics["per_class"]["serve"]["recall"], 1.0)


class EventLevelMetricsTests(unittest.TestCase):
    def test_temporal_iou_values(self):
        self.assertAlmostEqual(temporal_iou(0.0, 2.0, 1.0, 3.0), 1.0 / 3.0)
        self.assertAlmostEqual(temporal_iou(0.0, 2.0, 0.0, 2.0), 1.0)
        self.assertEqual(temporal_iou(0.0, 1.0, 2.0, 3.0), 0.0)

    def test_detects_split_attack_double_counting_and_computes_tiou(self):
        truth = [
            {"action": "attack", "start_seconds": 10.0, "end_seconds": 11.0},
            {"action": "serve", "start_seconds": 1.0, "end_seconds": 2.0},
            {"action": "background", "start_seconds": 5.0, "end_seconds": 6.0},
        ]
        preds = [
            # One true attack split into two predicted pieces: one matches (>=0.5), one is FP
            ActionEvent("m", "e1", 10000, 10600, "attack", 0.9, None, None, "auto_accepted", "v1"),
            ActionEvent("m", "e2", 10650, 11000, "attack", 0.85, None, None, "auto_accepted", "v1"),
            # Serve with exact match
            ActionEvent("m", "e3", 1000, 2000, "serve", 0.95, None, None, "auto_accepted", "v1"),
        ]
        report = event_level_metrics(truth, preds, tiou_threshold=0.5)
        attack = report["per_class"]["attack"]
        self.assertEqual(attack["tp"], 1)
        self.assertEqual(attack["fp"], 1)
        self.assertEqual(attack["fn"], 0)
        self.assertEqual(attack["true_count"], 1)
        self.assertEqual(attack["predicted_count"], 2)
        self.assertEqual(attack["signed_count_error"], 1)
        self.assertEqual(attack["abs_count_error"], 1)
        self.assertEqual(attack["relative_count_error"], 1.0)
        self.assertEqual(report["per_class"]["serve"]["f1"], 1.0)
        self.assertEqual(report["total_count_error"]["true_total"], 2)
        self.assertEqual(report["total_count_error"]["predicted_total"], 3)
        self.assertEqual(report["total_count_error"]["abs_error"], 1)

    def test_evaluate_events_against_manifest_and_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "truth.csv"
            manifest.write_text(
                "video_path,start_seconds,end_seconds,label,split\n"
                "match.mp4,1.0,2.0,serve,val\n"
                "match.mp4,10.0,11.0,attack,val\n",
                encoding="utf-8",
            )
            events_json = root / "events.json"
            events_json.write_text(
                json.dumps(
                    {
                        "format_version": 2,
                        "events": [
                            {"event_id": "evt_1", "action": "serve", "start_ms": 1000, "end_ms": 2000},
                            {"event_id": "evt_2", "action": "attack", "start_ms": 10000, "end_ms": 11000},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_json = root / "eval_report.json"
            result = evaluate_events_against_manifest(
                events_json,
                manifest,
                require_files=False,
                split="val",
                output_json=out_json,
            )
            self.assertEqual(result["metrics"]["micro_f1"], 1.0)
            self.assertTrue(out_json.is_file())

            args = build_parser().parse_args(
                [
                    "evaluate-events",
                    str(events_json),
                    str(manifest),
                    "--allow-missing-videos",
                    "--split",
                    "val",
                ]
            )
            cli_result = run_command(args)
            self.assertEqual(cli_result["metrics"]["total_tp"], 2)


if __name__ == "__main__":
    unittest.main()
