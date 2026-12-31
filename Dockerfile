# Standalone GPU render node for diffusers-ui (installed from PyPI).
# Self-contained — no repository build context required:
#   docker build -t diffusers-ui-render-node - < Dockerfile
# Pin a specific version:
#   docker build --build-arg DIFFUSERS_UI_SPEC="diffusers-ui==0.4.2" -t diffusers-ui-render-node:0.4.2 - < Dockerfile
# Run:
#   docker run --gpus all -p 8766:8766 \
#     -e DIFFUSERS_UI_RENDER_TOKEN=change-me \
#     -e HF_TOKEN=hf_... \
#     -v diffusers-ui-data:/data \
#     diffusers-ui-render-node

FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ARG DIFFUSERS_UI_SPEC=diffusers-ui

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8766 \
    HF_HOME=/data/huggingface \
    DIFFUSERS_UI_RENDER_CACHE_DIR=/data/render_node_cache \
    DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR=/data/sana_null_embeds

# Install uv from the official distroless image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Provision venv inheriting the base image's CUDA-matched torch & torchvision,
# matching the README "Install / With system torch" workflow.
# Kept in /opt/venv so mounting /workspace at runtime will not shadow it.
RUN uv venv --python "$(which python)" --system-site-packages --seed /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir "${DIFFUSERS_UI_SPEC}"

ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /workspace/diffusers-ui

RUN mkdir -p \
        "${HF_HOME}" \
        "${DIFFUSERS_UI_RENDER_CACHE_DIR}" \
        "${DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR}"

EXPOSE 8766

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8766'); tok = os.environ.get('DIFFUSERS_UI_RENDER_TOKEN', ''); req = urllib.request.Request(f'http://127.0.0.1:{port}/status', headers={'Authorization': f'Bearer {tok}'} if tok else {}); urllib.request.urlopen(req, timeout=4)"

CMD ["diffusers-ui-render-node"]
