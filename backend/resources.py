"""Locate the app's static assets in either supported layout.

Layouts
-------
Source checkout (development):
    <repo>/backend  +  sibling dirs  <repo>/frontend, <repo>/taesd

Installed wheel (after ``pip install diffusers_ui-*.whl``):
    <site-packages>/backend/_assets/{frontend,taesd}
    — copied into the package at build time by ``setup.py``.

The checkout location is preferred when present so that frontend edits are
picked up on reload without rebuilding anything.
"""
from __future__ import annotations

from pathlib import Path

_PKG_DIR = Path(__file__).parent        # .../backend
_REPO_ROOT = _PKG_DIR.parent            # source checkout root (dev only)


def _resource_dir(name: str) -> Path:
    """Return the directory holding asset ``name``, trying dev layout first."""
    repo_dir = _REPO_ROOT / name
    if repo_dir.is_dir():
        return repo_dir
    return _PKG_DIR / "_assets" / name


def frontend_dir() -> Path:
    """Static web UI (index.html, *.js, vendor/). May not exist in odd installs."""
    return _resource_dir("frontend")


def taesd_dir() -> Path:
    """Vendored tiny-decoder weights + taesd.py (backend/pipeline/preview.py)."""
    return _resource_dir("taesd")
