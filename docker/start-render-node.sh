#!/usr/bin/env bash
# Background launcher for diffusers-ui-render-node (designed for Vast.ai On-start script).
# Usage in Vast.ai template "On-start script":
#   /root/start-render-node.sh
# Extra CLI args are forwarded to diffusers-ui-render-node (e.g. --host 127.0.0.1 --log-level debug).
set -euo pipefail

BIN="/opt/venv/bin/diffusers-ui-render-node"
LOG_FILE="${RENDER_NODE_LOG:-/var/log/render-node.log}"
PID_FILE="${RENDER_NODE_PID:-/run/render-node.pid}"

if [[ -f "${PID_FILE}" ]]; then
    EXISTING_PID="$(cat "${PID_FILE}")"
    if [[ -n "${EXISTING_PID}" ]] && kill -0 "${EXISTING_PID}" 2>/dev/null; then
        echo "diffusers-ui-render-node is already running (pid ${EXISTING_PID}); logs: ${LOG_FILE}"
        exit 0
    fi
fi

mkdir -p "$(dirname "${LOG_FILE}")" "$(dirname "${PID_FILE}")"

nohup "${BIN}" "$@" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
echo "${PID}" > "${PID_FILE}"

echo "Started diffusers-ui-render-node (pid ${PID}); logs: ${LOG_FILE}"
