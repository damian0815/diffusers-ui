"""Tests for thin-client boot without torch/diffusers (DIFFUSERS_UI_MODE)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import resolve_runtime_mode


def test_resolve_runtime_mode_respects_explicit_values(monkeypatch):
    monkeypatch.setattr("backend.config.torch_available", lambda: True)
    assert resolve_runtime_mode("auto") == "local"
    assert resolve_runtime_mode("local") == "local"
    assert resolve_runtime_mode("remote") == "remote"

    monkeypatch.setattr("backend.config.torch_available", lambda: False)
    assert resolve_runtime_mode("auto") == "remote"
    assert resolve_runtime_mode("remote") == "remote"


def test_backend_main_imports_without_torch_or_diffusers():
    """Subprocess test: block torch/diffusers/transformers/safetensors via meta_path
    and verify backend.main imports cleanly in auto mode (detecting thin-client)."""
    script = r"""
import importlib.abc
import os
import sys

BLOCKED = ("torch", "diffusers", "transformers", "accelerate", "compel", "safetensors", "bitsandbytes", "torchao")

class BlockGPUImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ModuleNotFoundError(f"Blocked GPU import in thin-client test: {fullname}")
        return None

sys.meta_path.insert(0, BlockGPUImports())
os.environ["DIFFUSERS_UI_MODE"] = "auto"

import backend.main as main_mod
assert main_mod.runtime_mode == "remote", f"Expected remote, got {main_mod.runtime_mode}"
assert main_mod.app.state.mode == "remote"
assert main_mod.app.state.loader is None
assert main_mod.app.state.ti_trainer is None
assert main_mod.app.state.bsf_service is None
print("THIN_CLIENT_BOOT_OK")
"""
    env = os.environ.copy()
    env["DIFFUSERS_UI_MODE"] = "auto"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "THIN_CLIENT_BOOT_OK" in proc.stdout


@pytest.mark.asyncio
async def test_thin_client_disables_training_and_bsf_endpoints(client):
    """When ti_trainer and bsf_service are None (thin-client mode), their endpoints
    return 501 / disabled status cleanly."""
    app = client._transport.app
    app.state.mode = "remote"
    app.state.ti_trainer = None
    app.state.bsf_service = None

    status_resp = await client.get("/api/v1/queue/default/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["mode"] == "remote"
    assert status_resp.json()["thin_client"] is True

    ti_status = await client.get("/api/v1/training/status")
    # Note: test conftest app may not mount training router; mount check if present
    if ti_status.status_code != 404:
        assert ti_status.status_code == 200
        assert ti_status.json()["status"] == "disabled"

    bsf_runs = await client.get("/api/v1/bsf/runs")
    assert bsf_runs.status_code == 501
