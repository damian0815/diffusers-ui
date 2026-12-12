"""Build hook: make the wheel self-contained.

``frontend/`` and ``taesd/`` are siblings of ``backend/`` in the checkout
(``taesd`` is a git submodule), so they cannot live inside the package in
the source tree. This hook copies the runtime-needed subset into
``backend/_assets/`` **in the build tree**, and ``backend/resources.py``
finds them there at runtime (falling back to the checkout layout during
development).

Included assets:
  * frontend/  — all static UI files except JS tests (``*.test.js``,
    ``test-setup.js``) and junk (``__pycache__``, ``.DS_Store``)
  * taesd/     — ``taesd.py``, the ``*_decoder.pth`` preview weights and
    the MIT ``LICENSE`` (encoders/examples are never loaded)
"""
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

REPO_ROOT = Path(__file__).parent
ASSET_EXCLUDE_NAMES = {"test-setup.js", ".DS_Store"}
ASSET_EXCLUDE_SUFFIXES = (".test.js",)
TAESD_KEEP_NAMES = ("taesd.py", "LICENSE")


def _copy_frontend(src: Path, dest: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"frontend asset directory not found: {src}")
    for file in sorted(src.rglob("*")):
        rel = file.relative_to(src)
        if not file.is_file():
            continue
        if "__pycache__" in rel.parts or rel.name in ASSET_EXCLUDE_NAMES:
            continue
        if rel.name.endswith(ASSET_EXCLUDE_SUFFIXES):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)


def _copy_taesd(src: Path, dest: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(
            f"taesd asset directory not found: {src} "
            "(git submodule not checked out / not in the sdist?)"
        )
    dest.mkdir(parents=True, exist_ok=True)
    for file in sorted(src.iterdir()):
        keep = file.name in TAESD_KEEP_NAMES or (
            file.is_file() and file.name.endswith("_decoder.pth")
        )
        if keep:
            shutil.copy2(file, dest / file.name)


class build_py_with_assets(build_py):
    """Standard build_py plus the ``backend/_assets`` copy step."""

    def run(self) -> None:
        super().run()
        assets = Path(self.build_lib) / "backend" / "_assets"
        if assets.exists():  # a previous build's files must not linger
            shutil.rmtree(assets)
        _copy_frontend(REPO_ROOT / "frontend", assets / "frontend")
        _copy_taesd(REPO_ROOT / "taesd", assets / "taesd")


setup(cmdclass={"build_py": build_py_with_assets})
