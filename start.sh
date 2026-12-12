#!/usr/bin/env bash
# Start the diffusers-ui server.
#
# Works in both layouts:
#   1. Source checkout: ./start.sh            (uses uv; assets come from the repo)
#   2. Installed wheel: ./start.sh            (copies sit next to a venv that has
#                                              `pip install diffusers_ui-*.whl`)
#
# Environment variables (all optional):
#   DATA_DIR  Where gallery.db, images/, models.json, loras/ and embeddings/
#             live. Created if missing. Default: the current directory.
#   HOST      Bind address            (default 127.0.0.1)
#   PORT      Bind port               (default 8765)
#   PYTHON    Interpreter to use in the wheel layout (default: python3)
#
# Any extra arguments are passed through to the server, e.g.:
#   ./start.sh --port 9000
set -euo pipefail

DATA_DIR="${DATA_DIR:-$PWD}"
COMMON_ARGS=(--data-dir "$DATA_DIR")
[ -n "${HOST:-}" ] && COMMON_ARGS+=(--host "$HOST")
[ -n "${PORT:-}" ] && COMMON_ARGS+=(--port "$PORT")

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -d "$script_dir/backend" ] && command -v uv >/dev/null 2>&1; then
    # Layout 1 — source checkout: let uv own the venv.
    cd "$script_dir"
    exec uv run diffusers-ui "${COMMON_ARGS[@]}" "$@"
fi

# Layout 2 — installed wheel. Prefer the console script; fall back to
# `python -m backend` if the environment's bin dir is not on PATH.
PYTHON="${PYTHON:-python3}"
if command -v diffusers-ui >/dev/null 2>&1; then
    exec diffusers-ui "${COMMON_ARGS[@]}" "$@"
elif "$PYTHON" -c 'import backend' >/dev/null 2>&1; then
    exec "$PYTHON" -m backend "${COMMON_ARGS[@]}" "$@"
else
    cat >&2 <<'EOF'
error: diffusers-ui is not installed in this Python environment.
Install the wheel first, e.g.:
    python3 -m venv .venv && .venv/bin/pip install diffusers_ui-*.whl[gpu]
    source .venv/bin/activate && ./start.sh
EOF
    exit 1
fi
