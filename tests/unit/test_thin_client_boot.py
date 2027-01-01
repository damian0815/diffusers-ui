"""Tests for thin-client boot without torch/diffusers (DIFFUSERS_UI_MODE)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
from httpx import ASGITransport, AsyncClient

from backend import cli
from backend.config import resolve_runtime_mode


def test_resolve_runtime_mode_defaults_to_local_and_validates(monkeypatch):
    monkeypatch.delenv("DIFFUSERS_UI_MODE", raising=False)
    assert resolve_runtime_mode() == "local"
    assert resolve_runtime_mode("local") == "local"
    assert resolve_runtime_mode("remote") == "remote"
    assert resolve_runtime_mode("  REMOTE ") == "remote"

    monkeypatch.setenv("DIFFUSERS_UI_MODE", "remote")
    assert resolve_runtime_mode() == "remote"

    with pytest.raises(ValueError, match="Invalid runtime mode"):
        resolve_runtime_mode("auto")


def test_cli_mode_flag_defaults_and_choices(monkeypatch):
    monkeypatch.delenv("DIFFUSERS_UI_MODE", raising=False)
    assert cli.build_parser().parse_args([]).mode == "local"
    assert cli.build_parser().parse_args(["--mode", "local"]).mode == "local"
    assert cli.build_parser().parse_args(["--mode", "remote"]).mode == "remote"

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--mode", "auto"])


def test_cli_local_mode_exits_without_torch(monkeypatch, capsys):
    monkeypatch.delenv("DIFFUSERS_UI_MODE", raising=False)
    monkeypatch.setattr(cli, "torch_available", lambda: False)

    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 1
    assert "--mode remote" in capsys.readouterr().err


def test_cli_sets_mode_env_before_uvicorn(monkeypatch, tmp_path):
    monkeypatch.delenv("DIFFUSERS_UI_MODE", raising=False)
    from backend.config import settings

    monkeypatch.setattr(settings, "mode", "local")
    captured = {}

    def fake_run(app_str, **kwargs):
        captured["app"] = app_str
        captured["env_mode"] = os.environ.get("DIFFUSERS_UI_MODE")
        captured["settings_mode"] = settings.mode
        captured["kwargs"] = kwargs

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", fake_run)
    cli.main(["--mode", "remote", "--data-dir", str(tmp_path)])
    assert captured["app"] == "backend.main:app"
    assert captured["env_mode"] == "remote"
    assert captured["settings_mode"] == "remote"


def test_cli_mode_remote_boots_backend_main_in_remote_mode(tmp_path):
    """Subprocess regression test: `cli.main(['--mode', 'remote'])` must boot
    `backend.main` in remote mode even though `backend.cli` imports
    `backend.config` before setting `DIFFUSERS_UI_MODE`."""
    script = f"""
import importlib
import os
import sys
import uvicorn

sys.path.insert(0, os.getcwd())
from backend import cli

os.environ.pop("DIFFUSERS_UI_MODE", None)

def fake_run(app_str, **kwargs):
    mod_name, attr_name = app_str.split(":", 1)
    mod = importlib.import_module(mod_name)
    app = getattr(mod, attr_name)
    assert mod.runtime_mode == "remote", f"Expected remote, got {{mod.runtime_mode}}"
    assert app.state.mode == "remote", f"Expected remote, got {{app.state.mode}}"
    assert app.state.loader is None
    assert app.state.ti_trainer is None
    assert app.state.bsf_service is None

uvicorn.run = fake_run
cli.main(["--mode", "remote", "--data-dir", {str(tmp_path)!r}])
print("CLI_REMOTE_BOOT_OK")
"""
    env = os.environ.copy()
    env.pop("DIFFUSERS_UI_MODE", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CLI_REMOTE_BOOT_OK" in proc.stdout


def test_backend_main_imports_without_torch_in_remote_mode():
    """Subprocess test: block torch/diffusers/transformers/safetensors via meta_path
    and verify backend.main imports cleanly in remote mode."""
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
os.environ["DIFFUSERS_UI_MODE"] = "remote"

import backend.main as main_mod
assert main_mod.runtime_mode == "remote", f"Expected remote, got {main_mod.runtime_mode}"
assert main_mod.app.state.mode == "remote"
assert main_mod.app.state.loader is None
assert main_mod.app.state.ti_trainer is None
assert main_mod.app.state.bsf_service is None
print("THIN_CLIENT_BOOT_OK")
"""
    env = os.environ.copy()
    env["DIFFUSERS_UI_MODE"] = "remote"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "THIN_CLIENT_BOOT_OK" in proc.stdout


def test_backend_main_local_mode_fails_fast_without_torch():
    """Subprocess test: default local mode raises a clear error if torch is absent."""
    script = r"""
import importlib.abc
import os
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "torch":
            return None
        return None

import importlib.util
orig_find_spec = importlib.util.find_spec
def fake_find_spec(name, *args, **kwargs):
    if name == "torch":
        return None
    return orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = fake_find_spec

os.environ.pop("DIFFUSERS_UI_MODE", None)
try:
    import backend.main
except RuntimeError as exc:
    assert "--mode remote" in str(exc), f"Unexpected error: {exc}"
    print("LOCAL_NO_TORCH_GUARD_OK")
else:
    raise AssertionError("Expected RuntimeError when torch is absent in local mode")
"""
    env = os.environ.copy()
    env.pop("DIFFUSERS_UI_MODE", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LOCAL_NO_TORCH_GUARD_OK" in proc.stdout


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
