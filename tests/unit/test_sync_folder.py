from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import pytest

from backend.sync.client import SyncRemoteError
from backend.sync.folder import (
    FolderScanCancelled,
    FolderSyncClient,
    _read_file_bytes_chunked,
    _retry_io,
    normalize_folder_path,
    scan_import_folder,
)
from backend.sync.storage import SyncSourceStore


def test_normalize_folder_path_validation(tmp_path):
    with pytest.raises(ValueError):
        normalize_folder_path("")
    with pytest.raises(ValueError):
        normalize_folder_path("   ")
    with pytest.raises(ValueError):
        normalize_folder_path(str(tmp_path / "does_not_exist"))

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        normalize_folder_path(str(file_path))

    # require_exists=False allows normalizing paths that no longer exist
    missing = tmp_path / "gone"
    assert normalize_folder_path(str(missing), require_exists=False) == str(missing.resolve())

    # Valid directory
    assert normalize_folder_path(f"  {tmp_path}  ") == str(tmp_path.resolve())


def test_scan_import_folder_merges_galleries_and_skips_missing_json(tmp_path):
    # Model A -> Landscapes (png + json, jpg without json, orphan json)
    g1 = tmp_path / "Model A" / "Landscapes"
    g1.mkdir(parents=True)
    (g1 / "img1.png").write_bytes(b"png")
    (g1 / "img1.json").write_text("{}", encoding="utf-8")
    (g1 / "no_meta.jpg").write_bytes(b"jpg")
    (g1 / "orphan.json").write_text("{}", encoding="utf-8")
    (g1 / ".hidden.png").write_bytes(b"hidden")
    (g1 / ".hidden.json").write_text("{}", encoding="utf-8")

    # Model B -> Landscapes (jpeg + json, duplicate img1.png) and Portraits
    g2 = tmp_path / "Model B" / "Landscapes"
    g2.mkdir(parents=True)
    (g2 / "img2.jpeg").write_bytes(b"jpeg")
    (g2 / "img2.json").write_text("{}", encoding="utf-8")
    (g2 / "img1.png").write_bytes(b"dup")
    (g2 / "img1.json").write_text("{}", encoding="utf-8")

    g3 = tmp_path / "Model B" / "Portraits"
    g3.mkdir(parents=True)
    (g3 / "img3.JPG").write_bytes(b"jpg")
    (g3 / "img3.JSON").write_text("{}", encoding="utf-8")

    # Gallery with only images missing json should be omitted
    empty_g = tmp_path / "Model B" / "EmptyGallery"
    empty_g.mkdir(parents=True)
    (empty_g / "lone.png").write_bytes(b"png")

    # Hidden model dir should be ignored
    hidden_m = tmp_path / ".hidden_model" / "Landscapes"
    hidden_m.mkdir(parents=True)
    (hidden_m / "ignored.png").write_bytes(b"png")
    (hidden_m / "ignored.json").write_text("{}", encoding="utf-8")

    galleries = scan_import_folder(tmp_path)
    assert sorted(galleries.keys()) == ["Landscapes", "Portraits"]

    landscapes = galleries["Landscapes"]
    assert [e.image_name for e in landscapes] == ["img1.png", "img2.jpeg"]
    # First model folder (sorted) wins for duplicate img1.png
    assert landscapes[0].model_friendly_name == "Model A"
    assert landscapes[1].model_friendly_name == "Model B"

    portraits = galleries["Portraits"]
    assert [e.image_name for e in portraits] == ["img3.JPG"]
    assert portraits[0].model_friendly_name == "Model B"


async def test_folder_client_metadata_fallback_and_errors(tmp_path):
    g = tmp_path / "Friendly Model" / "Default"
    g.mkdir(parents=True)

    # 1. Missing model_name -> falls back to folder name; image_name matches file
    (g / "a.jpg").write_bytes(b"img-a")
    (g / "a.json").write_text(
        json.dumps({"image_name": "a.png", "prompt": "hello", "model_name": ""}),
        encoding="utf-8",
    )

    # 2. Explicit model_name in JSON -> preserved
    (g / "b.png").write_bytes(b"img-b")
    (g / "b.json").write_text(
        json.dumps({"prompt": "world", "model_name": "Explicit Name"}),
        encoding="utf-8",
    )

    # 3. Corrupt JSON -> raises SyncRemoteError
    (g / "bad.png").write_bytes(b"img-bad")
    (g / "bad.json").write_text("{not valid json", encoding="utf-8")

    # 4. Non-object JSON -> raises SyncRemoteError
    (g / "list.png").write_bytes(b"img-list")
    (g / "list.json").write_text("[1, 2, 3]", encoding="utf-8")

    async with FolderSyncClient(str(tmp_path)) as client:
        meta_a = await client.load_image_metadata({"image_name": "a.jpg"})
        assert meta_a["image_name"] == "a.jpg"
        assert meta_a["model_name"] == "Friendly Model"
        assert meta_a["prompt"] == "hello"

        meta_b = await client.load_image_metadata({"image_name": "b.png"})
        assert meta_b["image_name"] == "b.png"
        assert meta_b["model_name"] == "Explicit Name"

        with pytest.raises(SyncRemoteError, match="Invalid JSON"):
            await client.load_image_metadata({"image_name": "bad.png"})

        with pytest.raises(SyncRemoteError, match="JSON object"):
            await client.load_image_metadata({"image_name": "list.png"})


def test_sync_source_store_url_and_folder_entries(tmp_path):
    store_path = tmp_path / "sync_sources.json"
    # Seed legacy entry without source_type
    store_path.write_text(
        json.dumps([{"url": "http://legacy:8765", "label": "", "last_synced_at": None}]),
        encoding="utf-8",
    )

    store = SyncSourceStore(store_path)
    folder = tmp_path / "exports"
    folder.mkdir()

    store.upsert(str(folder), source_type="folder", last_synced_at="2026-12-30T10:00:00+00:00")
    sources = store.list()
    assert len(sources) == 2
    by_type = {s.source_type: s for s in sources}
    assert by_type["url"].url == "http://legacy:8765"
    assert by_type["folder"].url == str(folder.resolve())
    assert by_type["folder"].last_synced_at == "2026-12-30T10:00:00+00:00"

    # Remove folder even after it has been deleted from disk
    folder.rmdir()
    assert store.remove(str(folder), source_type="folder") is True
    assert len(store.list()) == 1
    assert store.list()[0].source_type == "url"


def test_retry_io_recovers_from_transient_oserror_and_stops_on_permanent():
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("stale NFS file handle")
        return "ok"

    assert _retry_io(_flaky, retry_delays=(0.0, 0.0), description="test op") == "ok"
    assert calls["n"] == 3

    # Permanent error (FileNotFoundError) must not retry
    perm_calls = {"n": 0}

    def _missing():
        perm_calls["n"] += 1
        raise FileNotFoundError("gone")

    with pytest.raises(SyncRemoteError, match="gone"):
        _retry_io(_missing, retry_delays=(0.0, 0.0), description="missing op")
    assert perm_calls["n"] == 1


def test_chunked_read_honors_stop_event(tmp_path):
    p = tmp_path / "big.bin"
    p.write_bytes(b"x" * 1024)
    stop = threading.Event()
    stop.set()
    with pytest.raises(FolderScanCancelled):
        _read_file_bytes_chunked(p, stop_event=stop, chunk_size=64)


async def test_folder_client_scan_progress_timeout_and_empty_file(tmp_path, monkeypatch):
    g1 = tmp_path / "M1" / "G1"
    g2 = tmp_path / "M2" / "G2"
    g1.mkdir(parents=True)
    g2.mkdir(parents=True)
    (g1 / "a.png").write_bytes(b"png-bytes")
    (g1 / "a.json").write_text("{}", encoding="utf-8")
    (g2 / "empty.png").write_bytes(b"")
    (g2 / "empty.json").write_text("{}", encoding="utf-8")

    progress_events: list[tuple[int, int, str]] = []

    async def _on_progress(dirs: int, imgs: int, label: str) -> None:
        progress_events.append((dirs, imgs, label))

    async with FolderSyncClient(
        str(tmp_path),
        on_scan_progress=_on_progress,
        retry_delays=(0.0,),
    ) as client:
        boards = await client.list_boards()
        assert len(boards) == 2
        assert progress_events == [
            (1, 1, "M1 / G1"),
            (2, 2, "M2 / G2"),
        ]
        # Empty 0-byte image file is rejected
        with pytest.raises(SyncRemoteError, match="empty"):
            await client.download_image("empty.png")

    # Timeout on a stalled network read
    def _slow_read(*args, **kwargs):
        time.sleep(0.25)
        return b"late"

    monkeypatch.setattr("backend.sync.folder._read_file_bytes_chunked", _slow_read)
    async with FolderSyncClient(
        str(tmp_path),
        retry_delays=(),
        read_timeout_s=0.05,
    ) as client:
        await client.list_boards()
        with pytest.raises(SyncRemoteError, match="Timed out"):
            await client.download_image("a.png")
