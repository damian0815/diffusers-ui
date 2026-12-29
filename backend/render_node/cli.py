"""Launcher for the standalone remote GPU render node — installed as the
``diffusers-ui-render-node`` console script.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from backend.config import torch_available


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffusers-ui-render-node",
        description="Start a standalone diffusers-ui remote GPU render node.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind address (env HOST, default 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8766")),
        help="Bind port (env PORT, default 8766).",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("DIFFUSERS_UI_RENDER_TOKEN", ""),
        help="Bearer token required by clients (env DIFFUSERS_UI_RENDER_TOKEN, default: none).",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("DIFFUSERS_UI_RENDER_CACHE_DIR", "render_node_cache"),
        help="Directory for synced LoRA/TI/image assets (env DIFFUSERS_UI_RENDER_CACHE_DIR, "
        "default: render_node_cache).",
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

    if not torch_available():
        print(
            "PyTorch is not installed; diffusers-ui-render-node requires PyTorch.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.environ["DIFFUSERS_UI_RENDER_TOKEN"] = args.token
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DIFFUSERS_UI_RENDER_CACHE_DIR"] = str(cache_dir)

    import uvicorn

    uvicorn.run(
        "backend.render_node.app:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
