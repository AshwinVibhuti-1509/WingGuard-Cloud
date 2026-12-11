"""Localhost-only Uvicorn entrypoint for WingGuard Structural Intelligence Studio."""
from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn
from studio.api.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WingGuard Studio local loopback server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1 loopback only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("SECURITY: WingGuard Studio binds strictly to localhost/127.0.0.1 by default.")

    app = create_app(data_dir=args.data_dir)
    if args.open_browser:
        webbrowser.open(f"http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
