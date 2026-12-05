"""Launch the local Spike-Trace player-identity review workbench.

Usage:
    .venv\\Scripts\\python.exe tools\\review_identity.py outputs\\identity-pipeline-smoke-r2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spiketrace.identity.review import serve_review_window


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch local browser review window for identity_results.json."
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Directory containing identity_results.json (and optional thumbnails/).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765).")
    parser.add_argument(
        "--roster",
        default=None,
        help="Optional comma-separated jersey numbers for quick-select chips (e.g. 1,2,5,7,9,10,11).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening a browser tab.",
    )
    args = parser.parse_args()
    roster = (
        tuple(item.strip() for item in args.roster.split(",") if item.strip())
        if args.roster
        else None
    )
    serve_review_window(
        args.results_dir,
        host=args.host,
        port=args.port,
        roster=roster,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
