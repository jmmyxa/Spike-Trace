"""Local browser workbench and auditable review store for player identity OCR.

Keeps raw ``identity_results.json`` immutable and persists human overrides
atomically into a sibling ``identity_reviews.json`` file with SHA-256 binding.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import socketserver
import urllib.parse
import webbrowser
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import TARGET_TEAMS, IdentityAssignment

IDENTITY_REVIEWS_FORMAT_VERSION = 1
REVIEW_DECISIONS = frozenset(
    {"confirm_number", "unreadable", "mixed_track", "opponent", "out_of_scope"}
)
_UI_TEMPLATE_PATH = Path(__file__).with_name("review_ui.html")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_decision_payload(
    track_id: str,
    decision: str,
    confirmed_number: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    if not isinstance(track_id, str) or not track_id.strip():
        raise ValueError("track_id must be a non-empty string.")
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"Unsupported decision: {decision!r}")
    if not isinstance(note, str):
        raise TypeError("note must be a string.")

    clean_number: str | None = None
    if decision == "confirm_number":
        if confirmed_number is None or not isinstance(confirmed_number, str):
            raise ValueError("confirm_number requires a digit string.")
        stripped = confirmed_number.strip()
        if not re.fullmatch(r"\d{1,2}", stripped) or stripped == "0":
            raise ValueError("confirmed_number must be a 1-2 digit jersey number (1-99).")
        clean_number = stripped
        team = "target"
    elif decision == "unreadable":
        team = "target"
    elif decision == "mixed_track":
        team = "unknown"
    elif decision == "opponent":
        team = "opponent"
    else:
        team = "out_of_scope"

    return {
        "track_id": track_id.strip(),
        "decision": decision,
        "team": team,
        "confirmed_number": clean_number,
        "note": note.strip(),
        "reviewed_at": _utc_now_iso(),
    }


def load_identity_results(results_path: str | Path) -> tuple[dict[str, Any], str]:
    """Load immutable ``identity_results.json`` and return ``(payload, sha256)``."""
    path = Path(results_path).expanduser().resolve()
    if path.is_dir():
        path = path / "identity_results.json"
    if not path.is_file():
        raise FileNotFoundError(f"identity_results.json not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != 1 or not isinstance(payload.get("tracks"), list):
        raise ValueError(f"Invalid identity_results.json structure: {path}")
    return payload, _sha256_file(path)


def init_empty_reviews(
    results_payload: Mapping[str, Any],
    *,
    source_results_sha256: str,
    source_results_file: str = "identity_results.json",
) -> dict[str, Any]:
    return {
        "format_version": IDENTITY_REVIEWS_FORMAT_VERSION,
        "video_id": str(results_payload.get("video_id", "")),
        "run_id": str(results_payload.get("run_id", "")),
        "target_team": str(results_payload.get("target_team", "target")),
        "source_results_file": source_results_file,
        "source_results_sha256": source_results_sha256,
        "updated_at": _utc_now_iso(),
        "decisions": {},
    }


def load_or_init_reviews(
    results_dir: str | Path,
    results_payload: Mapping[str, Any],
    *,
    source_results_sha256: str,
) -> tuple[dict[str, Any], Path]:
    """Load existing ``identity_reviews.json`` (verifying source hash) or create blank."""
    base_dir = Path(results_dir).expanduser().resolve()
    reviews_path = base_dir / "identity_reviews.json"
    if not reviews_path.is_file():
        return (
            init_empty_reviews(
                results_payload,
                source_results_sha256=source_results_sha256,
            ),
            reviews_path,
        )
    data = json.loads(reviews_path.read_text(encoding="utf-8"))
    if data.get("format_version") != IDENTITY_REVIEWS_FORMAT_VERSION:
        raise ValueError(f"Unsupported identity_reviews.json version: {reviews_path}")
    saved_hash = data.get("source_results_sha256")
    if saved_hash and saved_hash != source_results_sha256:
        raise ValueError(
            "identity_reviews.json source_results_sha256 does not match identity_results.json."
        )
    if not isinstance(data.get("decisions"), dict):
        raise TypeError(f"Invalid decisions map in {reviews_path}")
    return data, reviews_path


def save_reviews_atomic(reviews_payload: Mapping[str, Any], reviews_path: Path) -> None:
    reviews_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = reviews_path.parent / f".{reviews_path.name}.tmp"
    tmp_path.write_text(
        json.dumps(reviews_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(reviews_path)


def apply_identity_reviews(
    results_payload: Mapping[str, Any],
    reviews_payload: Mapping[str, Any],
) -> list[IdentityAssignment]:
    """Merge raw track predictions with human reviews without mutating raw outputs."""
    decisions: Mapping[str, Mapping[str, Any]] = reviews_payload.get("decisions", {})
    target_key = str(results_payload.get("target_team", "target")).lower()
    merged: list[IdentityAssignment] = []

    for track in results_payload.get("tracks", []):
        track_id = str(track["track_id"])
        start_ms = int(track["start_ms"])
        end_ms = max(int(track["end_ms"]), start_ms + 1)
        court_side = str(track.get("court_side", "unknown"))
        vis_state = str(track.get("visibility_state", "not_visible"))

        override = decisions.get(track_id)
        if override is not None:
            decision = str(override["decision"])
            if decision == "confirm_number":
                number = str(override["confirmed_number"])
                merged.append(
                    IdentityAssignment(
                        track_id=track_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        court_side=court_side,
                        team="target",
                        identity_ref=f"{target_key}:{number}",
                        number=number,
                        identity_status="confirmed",
                        number_status="confirmed",
                        assignment_confidence=1.0,
                        number_confidence=1.0,
                        visibility_state=vis_state,
                    )
                )
            elif decision == "unreadable":
                merged.append(
                    IdentityAssignment(
                        track_id=track_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        court_side=court_side,
                        team="target",
                        identity_ref=None,
                        number=None,
                        identity_status="unresolved",
                        number_status="unreadable",
                        assignment_confidence=0.0,
                        number_confidence=0.0,
                        visibility_state="occluded" if vis_state == "occluded" else "visible_blurred",
                    )
                )
            elif decision == "mixed_track":
                merged.append(
                    IdentityAssignment(
                        track_id=track_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        court_side=court_side,
                        team="unknown",
                        identity_ref=None,
                        number=None,
                        identity_status="rejected",
                        number_status="candidate",
                        assignment_confidence=0.0,
                        number_confidence=0.0,
                        visibility_state="occluded",
                    )
                )
            else:
                team_val = "opponent" if decision == "opponent" else "out_of_scope"
                merged.append(
                    IdentityAssignment(
                        track_id=track_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        court_side=court_side,
                        team=team_val,
                        identity_ref=None,
                        number=None,
                        identity_status="rejected",
                        number_status="not_visible",
                        assignment_confidence=1.0,
                        number_confidence=0.0,
                        visibility_state=vis_state,
                    )
                )
            continue

        merged.append(
            IdentityAssignment(
                track_id=track_id,
                start_ms=start_ms,
                end_ms=end_ms,
                court_side=court_side,
                team=str(track.get("team", "unknown")),
                identity_ref=track.get("identity_ref"),
                number=track.get("number"),
                identity_status=str(track.get("identity_status", "unresolved")),
                number_status=str(track.get("number_status", "not_visible")),
                assignment_confidence=float(track.get("assignment_confidence", 0.0)),
                number_confidence=float(track.get("number_confidence", 0.0)),
                visibility_state=vis_state,
            )
        )
    return merged


def summarize_review_audit(
    results_payload: Mapping[str, Any],
    reviews_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute review progress and live OCR precision/coverage on reviewed tracks."""
    tracks = list(results_payload.get("tracks", []))
    decisions: Mapping[str, Mapping[str, Any]] = reviews_payload.get("decisions", {})
    track_by_id = {str(item["track_id"]): item for item in tracks}

    pending_total = sum(1 for item in tracks if item.get("review_status") == "pending")
    pending_done = sum(
        1
        for item in tracks
        if item.get("review_status") == "pending" and str(item["track_id"]) in decisions
    )

    reviewed_target_readable = 0
    auto_confirmed_on_reviewed = 0
    auto_confirmed_correct = 0
    auto_confirmed_wrong = 0
    error_pairs: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()

    for tid, dec in decisions.items():
        decision_name = str(dec.get("decision", ""))
        decision_counts[decision_name] += 1
        raw = track_by_id.get(tid)
        if raw is None:
            continue

        raw_confirmed = (
            raw.get("identity_status") == "confirmed"
            and raw.get("number_status") == "confirmed"
            and raw.get("team") in TARGET_TEAMS
        )
        raw_num = raw.get("number")

        if decision_name == "confirm_number":
            reviewed_target_readable += 1
            true_num = str(dec.get("confirmed_number"))
            if raw_confirmed:
                auto_confirmed_on_reviewed += 1
                if raw_num == true_num:
                    auto_confirmed_correct += 1
                else:
                    auto_confirmed_wrong += 1
                    error_pairs[f"{raw_num}->{true_num}"] += 1
        elif raw_confirmed:
            # Model auto-confirmed a track that human rejected as unreadable/opponent/non-player
            auto_confirmed_on_reviewed += 1
            auto_confirmed_wrong += 1
            error_pairs[f"{raw_num}->{decision_name}"] += 1

    precision = (
        round(auto_confirmed_correct / auto_confirmed_on_reviewed, 4)
        if auto_confirmed_on_reviewed
        else None
    )
    coverage = (
        round(auto_confirmed_correct / reviewed_target_readable, 4)
        if reviewed_target_readable
        else None
    )
    return {
        "total_tracks": len(tracks),
        "reviewed_tracks": len(decisions),
        "mixed_track_count": decision_counts.get("mixed_track", 0),
        "pending_total": pending_total,
        "pending_done": pending_done,
        "pending_remaining": max(0, pending_total - pending_done),
        "decision_counts": dict(decision_counts),
        "reviewed_target_readable": reviewed_target_readable,
        "auto_confirmed_on_reviewed": auto_confirmed_on_reviewed,
        "auto_confirmed_correct": auto_confirmed_correct,
        "auto_confirmed_wrong": auto_confirmed_wrong,
        "auto_confirmed_precision": precision,
        "auto_confirmed_coverage": coverage,
        "top_error_pairs": error_pairs.most_common(10),
    }


class IdentityReviewSession:
    """In-process state manager backing the local HTTP review server."""

    def __init__(self, results_dir: str | Path, roster: tuple[str, ...] | None = None) -> None:
        resolved = Path(results_dir).expanduser().resolve()
        if resolved.is_file():
            resolved = resolved.parent
        self.results_dir = resolved
        self.results_path = resolved / "identity_results.json"
        self.results_payload, self.results_sha256 = load_identity_results(self.results_path)
        self.reviews_payload, self.reviews_path = load_or_init_reviews(
            self.results_dir,
            self.results_payload,
            source_results_sha256=self.results_sha256,
        )
        self.valid_track_ids = {str(t["track_id"]) for t in self.results_payload["tracks"]}
        self.roster = roster or self._infer_roster_suggestions()

    def _infer_roster_suggestions(self) -> tuple[str, ...]:
        numbers: set[str] = set()
        for track in self.results_payload.get("tracks", []):
            num = track.get("number")
            if isinstance(num, str) and num.isdigit():
                numbers.add(num)
            for cand in track.get("candidates", []):
                cnum = cand.get("number")
                if isinstance(cnum, str) and cnum.isdigit():
                    numbers.add(cnum)
        return tuple(sorted(numbers, key=lambda s: (int(s), s)))

    def get_state(self) -> dict[str, Any]:
        return {
            "results_dir": str(self.results_dir),
            "reviews_file": str(self.reviews_path),
            "roster_suggestions": list(self.roster),
            "results": self.results_payload,
            "reviews": self.reviews_payload,
            "audit": summarize_review_audit(self.results_payload, self.reviews_payload),
        }

    def save_decision(
        self,
        *,
        track_id: str,
        decision: str,
        confirmed_number: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        if track_id not in self.valid_track_ids:
            raise KeyError(f"Unknown track_id: {track_id}")
        entry = _validate_decision_payload(
            track_id=track_id,
            decision=decision,
            confirmed_number=confirmed_number,
            note=note,
        )
        self.reviews_payload["decisions"][track_id] = entry
        self.reviews_payload["updated_at"] = _utc_now_iso()
        save_reviews_atomic(self.reviews_payload, self.reviews_path)
        return {
            "saved": entry,
            "reviews": self.reviews_payload,
            "audit": summarize_review_audit(self.results_payload, self.reviews_payload),
        }

    def batch_confirm_auto(self, track_ids: list[str] | None = None) -> dict[str, Any]:
        """Confirm unreviewed AI auto-confirmed target tracks in one atomic write."""
        selected = set(track_ids) if track_ids is not None else None
        confirmed_ids: list[str] = []
        now = _utc_now_iso()
        for track in self.results_payload.get("tracks", []):
            tid = str(track["track_id"])
            if selected is not None and tid not in selected:
                continue
            if tid in self.reviews_payload["decisions"]:
                continue
            is_auto_confirmed = (
                track.get("identity_status") == "confirmed"
                and track.get("number_status") == "confirmed"
                and track.get("team") in TARGET_TEAMS
                and isinstance(track.get("number"), str)
            )
            if not is_auto_confirmed:
                continue
            entry = _validate_decision_payload(
                track_id=tid,
                decision="confirm_number",
                confirmed_number=str(track["number"]),
                note="spot_check_batch_confirmed",
            )
            entry["reviewed_at"] = now
            self.reviews_payload["decisions"][tid] = entry
            confirmed_ids.append(tid)
        if confirmed_ids:
            self.reviews_payload["updated_at"] = now
            save_reviews_atomic(self.reviews_payload, self.reviews_path)
        return {
            "confirmed_ids": confirmed_ids,
            "count": len(confirmed_ids),
            "reviews": self.reviews_payload,
            "audit": summarize_review_audit(self.results_payload, self.reviews_payload),
        }

    def delete_decision(self, track_id: str) -> dict[str, Any]:
        if track_id not in self.valid_track_ids:
            raise KeyError(f"Unknown track_id: {track_id}")
        removed = self.reviews_payload["decisions"].pop(track_id, None)
        self.reviews_payload["updated_at"] = _utc_now_iso()
        save_reviews_atomic(self.reviews_payload, self.reviews_path)
        return {
            "removed": removed is not None,
            "reviews": self.reviews_payload,
            "audit": summarize_review_audit(self.results_payload, self.reviews_payload),
        }

    def resolve_thumbnail_path(self, rel_path: str) -> Path | None:
        """Safely resolve a thumbnail path strictly inside ``results_dir``."""
        clean = urllib.parse.unquote(rel_path).lstrip("/")
        candidate = (self.results_dir / clean).resolve()
        try:
            candidate.relative_to(self.results_dir)
        except ValueError:
            return None
        if candidate.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            return None
        return candidate if candidate.is_file() else None


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_review_server(
    results_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    roster: tuple[str, ...] | None = None,
) -> tuple[_ThreadingHTTPServer, IdentityReviewSession]:
    """Create a local-only HTTP review workbench server (bind port 0 for auto)."""
    session = IdentityReviewSession(results_dir, roster=roster)
    ui_html = _UI_TEMPLATE_PATH.read_bytes()

    class ReviewHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(ui_html)
                return

            if parsed.path == "/api/state":
                self._send_json(200, session.get_state())
                return

            if parsed.path.startswith("/files/"):
                rel = parsed.path[len("/files/") :]
                img_path = session.resolve_thumbnail_path(rel)
                if img_path is None:
                    self._send_json(404, {"error": "Thumbnail not found."})
                    return
                content = img_path.read_bytes()
                ctype = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "max-age=300")
                self.end_headers()
                self.wfile.write(content)
                return

            self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path not in {"/api/decision", "/api/batch_confirm"}:
                self._send_json(404, {"error": "Not found."})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if parsed.path == "/api/batch_confirm":
                    raw_ids = body.get("track_ids")
                    track_ids = (
                        [str(item) for item in raw_ids] if isinstance(raw_ids, list) else None
                    )
                    result = session.batch_confirm_auto(track_ids=track_ids)
                else:
                    result = session.save_decision(
                        track_id=str(body.get("track_id", "")),
                        decision=str(body.get("decision", "")),
                        confirmed_number=body.get("confirmed_number"),
                        note=str(body.get("note", "")),
                    )
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            prefix = "/api/decision/"
            if not parsed.path.startswith(prefix):
                self._send_json(404, {"error": "Not found."})
                return
            track_id = urllib.parse.unquote(parsed.path[len(prefix) :])
            try:
                result = session.delete_decision(track_id)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, result)

    server = _ThreadingHTTPServer((host, port), ReviewHandler)
    return server, session


def serve_review_window(
    results_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    roster: tuple[str, ...] | None = None,
    open_browser: bool = True,
) -> None:
    """Launch the local identity review server and optionally open the browser."""
    server, session = create_review_server(results_dir, host=host, port=port, roster=roster)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"Spike-Trace 身份复核窗口已启动: {url}", flush=True)
    print(f"结果目录: {session.results_dir}", flush=True)
    print(f"人工复核将原子保存至: {session.reviews_path}", flush=True)
    print("按 Ctrl+C 停止服务。", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止身份复核窗口。", flush=True)
    finally:
        server.server_close()
