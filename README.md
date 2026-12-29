## Install

With system torch:

```bash 
mkdir /workspace/diffusers-ui
cd /workspace/diffusers-ui
uv venv --python "$(which python)" --system-site-packages
source .venv/bin/activate
python -m pip install diffusers-ui
diffusers-ui
```

## Run from source

```bash
uv sync
uv run diffusers-ui
# Open http://localhost:8765
```

To start paused, set `START_PAUSED=1` in your environment.

## Remote GPU Pool (Thin Client + Render Nodes over SSH Tunnels)

You can run the UI, SQLite gallery, queue, and LoRA/model catalog on a lightweight local thin client (no PyTorch or GPU required) while delegating image generation to one or more remote GPU render nodes (e.g. Vast.ai / RunPod) with automatic round-robin failover.

### 1. Start a render node on each GPU machine

```bash
# On the GPU box (uses the GPU box's HF_TOKEN for gated/private HF repos):
export DIFFUSERS_UI_RENDER_TOKEN="choose-a-strong-token"
export HF_TOKEN="hf_..."
uv run diffusers-ui-render-node
```

### 2. Forward the render node port over SSH

```bash
# On your local machine (use distinct local ports for multiple GPUs):
ssh -N -L 8766:127.0.0.1:8766 user@gpu-box-1
ssh -N -L 8767:127.0.0.1:8766 user@gpu-box-2
```

### 3. Run the thin client locally

Lightweight install without `torch`/`diffusers`:

```bash
uv venv .venv-thin
uv pip install --python .venv-thin -r requirements-thin.txt
uv pip install --python .venv-thin --no-deps -e .
.venv-thin/bin/diffusers-ui --mode remote
```

Or from a regular checkout with `uv`:

```bash
uv run diffusers-ui --mode remote
```

(`--mode` defaults to `local`; pass `--mode remote` or set `DIFFUSERS_UI_MODE=remote` to render on remote GPU nodes instead of the local GPU.)

Open `http://localhost:8765`, switch to the **GPUs** tab, and register each forwarded URL (`http://127.0.0.1:8766`, `http://127.0.0.1:8767`, …) with its bearer token. LoRAs, TI embeddings, and img2img/reference images stay on the thin client and sync on demand by SHA-256 content hash.
