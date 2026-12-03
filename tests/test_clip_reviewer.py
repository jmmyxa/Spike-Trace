import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib import request

from spiketrace.cli import build_parser
from spiketrace.clip_reviewer import (
    ClipReviewStore,
    create_review_server,
    dispatch_request,
    parse_byte_range,
)


class ClipReviewerTests(unittest.TestCase):
    def test_parse_byte_range_variants(self):
        self.assertEqual(parse_byte_range("bytes=0-3", 10), (0, 3))
        self.assertEqual(parse_byte_range("bytes=5-", 10), (5, 9))
        self.assertEqual(parse_byte_range("bytes=-4", 10), (6, 9))
        self.assertEqual(parse_byte_range("bytes=0-999", 10), (0, 9))
        self.assertIsNone(parse_byte_range("bytes=10-12", 10))
        self.assertIsNone(parse_byte_range("bytes=5-2", 10))
        self.assertIsNone(parse_byte_range("invalid", 10))

    def test_store_decision_persistence_resume_and_csv_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "sample.mp4"
            video.write_bytes(b"0123456789abcdef")
            events_json = root / "events.json"
            events_json.write_text(
                json.dumps(
                    {
                        "format_version": 2,
                        "video": {"path": str(video)},
                        "events": [
                            {
                                "event_id": "evt_000001",
                                "start_ms": 1000,
                                "end_ms": 2000,
                                "action": "dig",
                                "raw_action": "underhand_pass",
                                "confidence": 0.72,
                                "status": "needs_review",
                                "rally_index": 1,
                                "review_reasons": ["low_confidence"],
                                "team_side": "near",
                            },
                            {
                                "event_id": "evt_000002",
                                "start_ms": 8000,
                                "end_ms": 9000,
                                "action": "serve",
                                "confidence": 0.94,
                                "status": "auto_accepted",
                                "rally_index": 2,
                                "review_reasons": [],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_json = root / "reviewed_events.json"
            store = ClipReviewStore.load(events_json, output_json=out_json)
            self.assertTrue(store.only_needs_review)
            store.record_decision(
                event_id="evt_000001",
                action="receive",
                start_seconds=1.1,
                end_seconds=1.9,
                notes="confirmed first touch",
            )

            # Reloading resumes previously saved decision
            reloaded = ClipReviewStore.load(events_json, output_json=out_json)
            snap = reloaded.snapshot()
            self.assertEqual(snap["summary"]["reviewed_total"], 1)
            self.assertEqual(snap["summary"]["reviewed_needs_review"], 1)
            self.assertEqual(snap["items"][0]["decision"]["action"], "receive")

            csv_path = reloaded.export_manifest_csv()
            rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "receive")
            self.assertEqual(rows[0]["start_seconds"], "1.100")
            self.assertEqual(rows[0]["end_seconds"], "1.900")
            self.assertEqual(rows[0]["notes"], "confirmed first touch")

            with self.assertRaises(ValueError):
                reloaded.record_decision(event_id="evt_000001", action="invalid_label")

    def test_http_dispatch_range_streaming_and_api_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "clip.mp4"
            video.write_bytes(b"ABCDEFGHIJ")
            events_json = root / "events.json"
            events_json.write_text(
                json.dumps(
                    {
                        "video": {"path": str(video)},
                        "events": [
                            {
                                "event_id": "evt_1",
                                "start_ms": 500,
                                "end_ms": 1500,
                                "action": "attack",
                                "confidence": 0.6,
                                "status": "needs_review",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            store = ClipReviewStore.load(events_json)

            status, _, data = dispatch_request(store, "GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("Spike-Trace 极简切片复核器", data.decode("utf-8"))

            status, headers, data = dispatch_request(
                store, "GET", "/video", headers={"Range": "bytes=2-5"}
            )
            self.assertEqual(status, 206)
            self.assertEqual(headers["Content-Range"], "bytes 2-5/10")
            self.assertEqual(data, b"CDEF")

            status, _, _ = dispatch_request(
                store, "GET", "/video", headers={"Range": "bytes=99-120"}
            )
            self.assertEqual(status, 416)

            status, _, data = dispatch_request(
                store,
                "POST",
                "/api/decision",
                body=json.dumps(
                    {"event_id": "evt_1", "action": "block", "notes": "clean touch"}
                ).encode("utf-8"),
            )
            self.assertEqual(status, 200)
            body = json.loads(data.decode("utf-8"))
            self.assertEqual(body["decision"]["action"], "block")
            self.assertEqual(body["state"]["summary"]["reviewed_total"], 1)

            status, _, data = dispatch_request(store, "POST", "/api/export-csv")
            self.assertEqual(status, 200)
            export_body = json.loads(data.decode("utf-8"))
            self.assertTrue(Path(export_body["csv_path"]).is_file())

            # Also verify live socket server when host permits loopback connect
            server = create_review_server(store, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                try:
                    with request.urlopen(f"{base_url}/api/state") as resp:
                        self.assertEqual(resp.status, 200)
                except OSError:
                    pass
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_review_web_cli_parser(self):
        args = build_parser().parse_args(
            [
                "review-web",
                "outputs/events.json",
                "--video",
                "data/match.mp4",
                "--port",
                "9000",
                "--pad-seconds",
                "2.0",
                "--all-events",
                "--no-browser",
            ]
        )
        self.assertEqual(args.command, "review-web")
        self.assertEqual(args.port, 9000)
        self.assertEqual(args.pad_seconds, 2.0)
        self.assertTrue(args.all_events)
        self.assertTrue(args.no_browser)


if __name__ == "__main__":
    unittest.main()
