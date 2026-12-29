"""Unit tests for backend.export_cli."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

from backend.export_cli import (
    _compression_for_path,
    build_parser,
    inspect_portability,
)


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.output is None
    assert args.no_loras is False
    assert args.force is False


def test_parser_explicit_flags():
    args = build_parser().parse_args(
        ["backup.zip", "--data-dir", "/tmp/data", "--no-loras", "--force"]
    )
    assert args.output == "backup.zip"
    assert args.data_dir == "/tmp/data"
    assert args.no_loras is True
    assert args.force is True


def test_compression_uses_stored_for_media_and_weights():
    for name in ("a.jpg", "b.JPEG", "c.png", "d.safetensors", "e.pt"):
        assert _compression_for_path(Path(name)) == zipfile.ZIP_STORED
    for name in ("gallery.db", "models.json", "loras.json", "notes.txt"):
        assert _compression_for_path(Path(name)) == zipfile.ZIP_DEFLATED


def test_inspect_portability_flags_external_models_and_absolute_loras(tmp_path: Path):
    models = {
        "k1": {
            "name": "sana-custom",
            "source_type": "hf_repo_id",
            "source": "Efficient-Large-Model/SANA1.5",
            "transformer_override": "/external/models/sana.safetensors",
        },
        "k2": {
            "name": "local-zimage",
            "source_type": "local_path",
            "source": "/root/zq/Z-Image-Turbo",
            "transformer_override": None,
        },
        "k3": {
            "name": "hf-clean",
            "source_type": "hf_repo_id",
            "source": "org/repo",
            "transformer_override": None,
        },
    }
    (tmp_path / "models.json").write_text(json.dumps(models))

    loras = {
        "l1": {
            "name": "in-tree",
            "path": str(tmp_path / "loras" / "a.safetensors"),
        },
        "l2": {
            "name": "external",
            "path": "/other/dir/b.safetensors",
        },
    }
    (tmp_path / "loras.json").write_text(json.dumps(loras))

    warnings = inspect_portability(tmp_path, include_loras=True)
    joined = "\n".join(warnings)
    assert "sana-custom" in joined
    assert "/external/models/sana.safetensors" in joined
    assert "local-zimage" in joined
    assert "/root/zq/Z-Image-Turbo" in joined
    assert "hf-clean" not in joined
    assert "1 entry/entries store absolute paths" in joined
    assert "1 entry/entries point outside" in joined


def test_inspect_portability_silent_when_clean(tmp_path: Path):
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "k1": {
                    "name": "hf-only",
                    "source_type": "hf_repo_id",
                    "source": "org/model",
                    "transformer_override": None,
                }
            }
        )
    )
    assert inspect_portability(tmp_path) == []
