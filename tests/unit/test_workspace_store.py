from __future__ import annotations

import pytest

from backend.workspaces.store import WorkspaceStore, normalize_workspace_path


def test_normalize_workspace_path_validation(tmp_path):
    with pytest.raises(ValueError):
        normalize_workspace_path("")
    with pytest.raises(ValueError):
        normalize_workspace_path(str(tmp_path / "missing"))

    f = tmp_path / "file.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        normalize_workspace_path(str(f))

    assert normalize_workspace_path(str(tmp_path)) == str(tmp_path.resolve())
    assert normalize_workspace_path(
        str(tmp_path / "missing"), require_exists=False
    ) == str((tmp_path / "missing").resolve())


def test_workspace_store_crud_and_active_persistence(tmp_path):
    store = WorkspaceStore(tmp_path / "workspaces.json")
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    assert store.get_active_path() is None
    assert store.list() == []

    e_a = store.upsert(str(ws_a), name="Project A", set_active=True, last_used_at="2026-12-30T10:00:00+00:00")
    assert e_a.name == "Project A"
    assert store.get_active_path() == str(ws_a.resolve())

    e_b = store.upsert(str(ws_b), set_active=True, last_used_at="2026-12-30T11:00:00+00:00")
    assert e_b.name == "ws_b"
    assert store.get_active_path() == str(ws_b.resolve())
    assert [w.name for w in store.list()] == ["ws_b", "Project A"]

    renamed = store.rename(str(ws_b), "Project B")
    assert renamed is not None and renamed.name == "Project B"

    assert store.remove(str(ws_b)) is True
    assert store.get_active_path() is None
    assert len(store.list()) == 1
    assert store.remove(str(ws_b)) is False
