"""Launcher for the app — installed as the ``diffusers-ui`` console script
and runnable as ``python -m backend``.

The app resolves all of its runtime data (gallery.db, images/, models.json,
loras/, embeddings/) relative to the **current working directory**
(see ``backend/config.py``), so this launcher switches into the chosen data
directory before starting uvicorn. That makes an installed wheel runnable
from anywhere.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from backend.config import settings, torch_available


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffusers-ui",
        description="Start the diffusers-ui image generation server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind address (env HOST, default 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8765")),
        help="Bind port (env PORT, default 8765).",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DIFFUSERS_UI_DATA_DIR", "."),
        help="Directory that holds/gets gallery.db, images/, models.json, "
        "loras/ and embeddings/ (env DIFFUSERS_UI_DATA_DIR, default: the "
        "current directory). Created if missing.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "remote"],
        default=os.environ.get("DIFFUSERS_UI_MODE", "local").strip().lower() or "local",
        help="Rendering mode: 'local' uses this machine's GPU, 'remote' uses "
        "configured remote render nodes (env DIFFUSERS_UI_MODE, default: local).",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "info"),
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="uvicorn log level (env LOG_LEVEL, default info).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.mode == "local" and not torch_available():
        print(
            "PyTorch is not installed; restart with --mode remote to use remote GPUs.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.environ["DIFFUSERS_UI_MODE"] = args.mode
    settings.mode = args.mode

    data_dir = Path(args.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(data_dir)

    import uvicorn

    # Import-by-string so the app module loads with the data directory set.
    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
