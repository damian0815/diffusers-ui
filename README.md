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


## Run

```bash
uv sync
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8765 --reload
# Open http://localhost:8765
```

to start paused, set START_PAUSED=1 in your environment.