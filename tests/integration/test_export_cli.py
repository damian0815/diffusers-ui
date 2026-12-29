"""Integration tests for diffusers-ui-export."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import zipfile

import pytest

from backend.export_cli import export_data_dir, main


def _create_wal_gallery_db(db_path: Path) -> sqlite3.Connection:
    """Create a WAL-mode SQLite DB and keep an open connection with live WAL frames."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")  # keep writes in -wal
    conn.execute(
        "CREATE TABLE images (id INTEGER PRIMARY KEY, image_name TEXT UNIQUE, prompt TEXT)"
    )
    conn.execute(
        "INSERT INTO images (image_name, prompt) VALUES (?, ?)",
        ("img_001.jpg", "a red fox in snow"),
    )
    conn.commit()
    return conn


def _populate_data_dir(data_dir: Path) -> sqlite3.Connection:
    conn = _create_wal_gallery_db(data_dir / "gallery.db")

    (data_dir / "images" / "thumbs").mkdir(parents=True)
    (data_dir / "images" / "img_001.jpg").write_bytes(b"\xff\xd8\xffdummy-jpg")
    (data_dir / "images" / "thumbs" / "img_001.jpg").write_bytes(b"\xff\xd8\xffthumb")

    (data_dir / "loras").mkdir()
    (data_dir / "loras" / "style.safetensors").write_bytes(b"fake-lora-bytes")

    (data_dir / "embeddings").mkdir()
    (data_dir / "embeddings" / "ti.safetensors").write_bytes(b"fake-ti")

    (data_dir / "sana_null_embeds").mkdir()
    (data_dir / "sana_null_embeds" / "sana.safetensors").write_bytes(b"fake-null")

    (data_dir / "models.json").write_text(
        json.dumps(
            {
                "m1": {
                    "name": "sana-override",
                    "source_type": "hf_repo_id",
                    "source": "Efficient-Large-Model/SANA1.5",
                    "transformer_override": "/workspace/models/override.safetensors",
                }
            }
        )
    )
    (data_dir / "loras.json").write_text(
        json.dumps(
            {
                "l1": {
                    "name": "style",
                    "path": str(data_dir / "loras" / "style.safetensors"),
                }
            }
        )
    )
    (data_dir / "batch_state.json").write_text('{"probe_batch_size": 2}')

    # Non-exportable directories that must never end up in the archive
    (data_dir / ".venv" / "bin").mkdir(parents=True)
    (data_dir / ".venv" / "bin" / "python").write_text("binary")
    (data_dir / "vastside").mkdir()
    (data_dir / "vastside" / "notes.txt").write_text("unrelated")

    return conn


def test_export_snapshots_live_wal_and_excludes_non_runtime_dirs(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conn = _populate_data_dir(data_dir)
    try:
        # Confirm WAL file actually exists and holds our uncommitted-to-main-db write
        assert (data_dir / "gallery.db-wal").is_file()

        out_zip = tmp_path / "out.zip"
        result = export_data_dir(data_dir, out_zip)
    finally:
        conn.close()

    assert result.output_path == out_zip
    assert len(result.warnings) == 2

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert "gallery.db" in names
        assert "gallery.db-wal" not in names
        assert "gallery.db-shm" not in names
        assert "images/img_001.jpg" in names
        assert "images/thumbs/img_001.jpg" in names
        assert "loras/style.safetensors" in names
        assert "embeddings/ti.safetensors" in names
        assert "sana_null_embeds/sana.safetensors" in names
        assert "models.json" in names
        assert "loras.json" in names
        assert "batch_state.json" in names
        assert not any(n.startswith(".venv/") for n in names)
        assert not any(n.startswith("vastside/") for n in names)

        # Already-compressed files use ZIP_STORED; SQLite uses ZIP_DEFLATED
        assert zf.getinfo("images/img_001.jpg").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("loras/style.safetensors").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("gallery.db").compress_type == zipfile.ZIP_DEFLATED

        # Extract into a fresh directory and verify the WAL row survived intact
        restore_dir = tmp_path / "restored"
        zf.extractall(restore_dir)

    restored_conn = sqlite3.connect(restore_dir / "gallery.db")
    try:
        rows = restored_conn.execute(
            "SELECT image_name, prompt FROM images"
        ).fetchall()
    finally:
        restored_conn.close()
    assert rows == [("img_001.jpg", "a red fox in snow")]


def test_export_no_loras_omits_loras_dir(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conn = _populate_data_dir(data_dir)
    try:
        out_zip = tmp_path / "no_loras.zip"
        export_data_dir(data_dir, out_zip, include_loras=False)
    finally:
        conn.close()

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
    assert "gallery.db" in names
    assert "images/img_001.jpg" in names
    assert not any(n.startswith("loras/") for n in names)


def test_export_refuses_overwrite_unless_forced(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conn = _populate_data_dir(data_dir)
    try:
        out_zip = tmp_path / "exists.zip"
        out_zip.write_bytes(b"old")

        with pytest.raises(FileExistsError):
            export_data_dir(data_dir, out_zip, force=False)

        export_data_dir(data_dir, out_zip, force=True)
        assert zipfile.is_zipfile(out_zip)
    finally:
        conn.close()


def test_cli_main_exits_nonzero_when_gallery_db_missing(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path / "out.zip"), "--data-dir", str(tmp_path)])
    assert exc_info.value.code == 1
    assert "No gallery.db found" in capsys.readouterr().err


def test_cli_main_end_to_end_prints_summary_and_warnings(tmp_path: Path, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conn = _populate_data_dir(data_dir)
    out_zip = tmp_path / "cli_out.zip"
    try:
        main([str(out_zip), "--data-dir", str(data_dir)])
    finally:
        conn.close()

    captured = capsys.readouterr()
    assert out_zip.is_file()
    assert "Exported " in captured.out
    assert "Warning: models.json:" in captured.err
    assert "Warning: loras.json:" in captured.err
