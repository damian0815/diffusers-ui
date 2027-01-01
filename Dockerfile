# Standalone GPU render node for diffusers-ui (built from repository source).
# Build from the repository root:
#   docker build -t diffusers-ui-render-node .
# Run:
#   docker run --gpus all -p 8766:8766 \
#     -e DIFFUSERS_UI_RENDER_TOKEN=change-me \
#     -e HF_TOKEN=hf_... \
#     -v diffusers-ui-data:/data \
#     diffusers-ui-render-node

FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HOST=0.0.0.0 \
    PORT=8766 \
    HF_HOME=/data/huggingface \
    DIFFUSERS_UI_RENDER_CACHE_DIR=/data/render_node_cache \
    DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR=/data/sana_null_embeds

# Install uv from the official distroless image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Create a venv inheriting the base image's CUDA-matched torch & torchvision.
# pyproject.toml's [tool.uv] override-dependencies ensures uv never overwrites them.
# Kept in /opt/venv so mounting /workspace at runtime will not shadow it.
RUN uv venv --python "$(which python)" --system-site-packages /opt/venv

ENV PATH="/opt/venv/bin:${PATH}"

# 1. Install third-party dependencies first for better Docker layer caching.
COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project

# 2. Copy package source and assets required by setup.py, then install the project.
COPY setup.py ./
COPY backend ./backend
COPY frontend ./frontend
COPY taesd ./taesd
RUN uv sync --no-dev --no-editable

# Background start script for Vast.ai "Interactive shell server, SSH" On-start script.
COPY --chmod=755 docker/start-render-node.sh /root/start-render-node.sh

WORKDIR /workspace/diffusers-ui

RUN mkdir -p \
        "${HF_HOME}" \
        "${DIFFUSERS_UI_RENDER_CACHE_DIR}" \
        "${DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR}"

EXPOSE 8766

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8766'); tok = os.environ.get('DIFFUSERS_UI_RENDER_TOKEN', ''); req = urllib.request.Request(f'http://127.0.0.1:{port}/status', headers={'Authorization': f'Bearer {tok}'} if tok else {}); urllib.request.urlopen(req, timeout=4)"

CMD ["diffusers-ui-render-node"]
