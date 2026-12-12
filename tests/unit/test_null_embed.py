"""Unit tests for the SANA y_embedding provisioning module (diffusers-ui-0p6).

The extraction tests build a genuine PyTorch zip checkpoint with ``torch.save``
and assert the zip-slicing path reproduces the tensor byte-for-byte — the same
mechanism the remote tier uses over HTTP range reads.
"""
import hashlib
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from backend.config import settings
from backend.model_registry import null_embed

KEY = "y_embedder.y_embedding"


@pytest.fixture
def sidecar_dir(tmp_path, monkeypatch):
    """An empty provisioning target dir + a clean job registry."""
    root = tmp_path / "sana_null_embeds"
    root.mkdir()
    monkeypatch.setattr(settings, "sana_null_embeds_dir", root)
    null_embed.jobs.reset()
    return root


def make_pth(path: Path, *, shape=(300, 16), key: str = KEY) -> torch.Tensor:
    """Write a torch.save checkpoint shaped like SANA's raw .pth; return the
    trained-null tensor it contains."""
    y = torch.randn(*shape)
    state = {key: y, "model.layers.0.weight": torch.randn(64, 64),
             "model.blocks.0.weight": torch.randn(32, 32),
             "model.blocks.1.weight": torch.randn(32, 32)}
    torch.save({"state_dict": state}, str(path))
    return y


def sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def make_model_dir(tmp_path, name: str, *, caption_channels: int = 16,
                   shape=(300, 16)) -> tuple[str, torch.Tensor]:
    """A local SANA-shaped model dir: transformer/config.json + a raw .pth.
    Returns (source, trained-null tensor)."""
    model_dir = tmp_path / name
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "transformer" / "config.json").write_text(
        json.dumps({"caption_channels": caption_channels}))
    (model_dir / "checkpoints").mkdir()
    y = make_pth(model_dir / "checkpoints" / f"{name}.pth", shape=shape)
    return str(model_dir), y


# ── naming (one rule, shared with loader._attach_sana_null_embed) ───────────

def test_write_path_strips_the_diffusers_suffix(sidecar_dir):
    got = null_embed.sidecar_write_path(
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers")
    assert got == sidecar_dir / "SANA1.5_1.6B_1024px.safetensors"


def test_read_candidates_cover_both_names(sidecar_dir):
    assert [p.name for p in null_embed.sidecar_candidates("/models/my_sana_merge")] == \
        ["my_sana_merge.safetensors"]
    assert [p.name for p in null_embed.sidecar_candidates(
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers")] == [
        "SANA1.5_1.6B_1024px.safetensors",
        "SANA1.5_1.6B_1024px_diffusers.safetensors",
    ]


# ── extraction ─────────────────────────────────────────────────────────────

def test_extract_slices_the_buffer_out_of_a_real_checkpoint(tmp_path, sidecar_dir):
    pth = tmp_path / "SANA.pth"
    y = make_pth(pth)
    provenance: dict = {}

    got = null_embed.extract_from_pth(pth, caption_channels=16, provenance=provenance)

    assert torch.equal(got, y)
    assert provenance["source_key"] == KEY
    assert provenance["bytes"] == y.numel() * 4
    assert sha(got) == sha(y)


def test_extract_refuses_to_guess_the_width(tmp_path, sidecar_dir):
    """A wrong-width sidecar is silently dropped by the loader, so an unknown
    caption_channels must abort rather than write a flat [1, numel] tensor."""
    pth = tmp_path / "SANA.pth"
    make_pth(pth, shape=(1, 16))   # one row: no way to infer the grid

    with pytest.raises(null_embed.NullEmbedError, match="caption_channels is unknown"):
        null_embed.extract_from_pth(pth)


def test_extract_refuses_a_checkpoint_without_the_key(tmp_path, sidecar_dir):
    pth = tmp_path / "no_key.pth"
    torch.save({"state_dict": {"model.x": torch.randn(8, 8)}}, str(pth))

    with pytest.raises(null_embed.NullEmbedError, match="not present in data.pkl"):
        null_embed.extract_from_pth(pth)


def test_extract_rejects_a_width_that_conflicts_with_caption_channels(tmp_path, sidecar_dir):
    pth = tmp_path / "wrong_width.pth"
    make_pth(pth, shape=(300, 999))

    with pytest.raises(null_embed.NullEmbedError):
        null_embed.extract_from_pth(pth, caption_channels=16)


def test_storage_member_lookup_explains_a_non_torch_archive(tmp_path, sidecar_dir):
    pth = tmp_path / "junk.pth"
    with zipfile.ZipFile(pth, "w") as zf:
        zf.writestr("hello.txt", "not a torch archive")

    with zipfile.ZipFile(pth) as zf:
        member, reason = null_embed.find_storage_member(zf, set(zf.namelist()), KEY)

    assert member is None
    assert "data.pkl" in reason


def test_storage_member_skips_a_deflate_compressed_storage(tmp_path, sidecar_dir):
    """Compressed members aren't the raw tensor bytes, so a range read would be a
    lie — the tier-3 download path must be taken instead."""
    pth = tmp_path / "compressed.pth"
    y = torch.randn(300, 16)
    payload = y.contiguous().numpy().tobytes()
    prefix = "ckpt"
    # Smallest archive that reads as [key, storage-id] for find_storage_member.
    import pickle
    raw = pickle.dumps([KEY, "0"], protocol=2)
    with zipfile.ZipFile(pth, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}/data.pkl", raw)
        zf.writestr(f"{prefix}/data/0", payload)

    with zipfile.ZipFile(pth) as zf:
        member, reason = null_embed.find_storage_member(zf, set(zf.namelist()), KEY)

    assert member is None, (member, reason)


# ── writing ────────────────────────────────────────────────────────────────

def test_write_sidecar_records_sha256_provenance(sidecar_dir):
    dest = sidecar_dir / "Model.safetensors"
    y = torch.randn(300, 16)

    record = null_embed.write_sidecar(y, dest, provenance={"source_repo": "o/r"},
                                      caption_channels=16)

    assert torch.equal(load_file(str(dest))[null_embed.SIDECAR_KEY], y)
    assert record["sha256"] == sha(y)
    assert record["shape"] == [300, 16] and record["dtype"] == "torch.float32"
    assert json.loads(null_embed.provenance_path(dest).read_text())["source_repo"] == "o/r"


def test_write_sidecar_rejects_mismatched_width(sidecar_dir):
    with pytest.raises(null_embed.NullEmbedError, match="does not match"):
        null_embed.write_sidecar(torch.randn(4, 7), sidecar_dir / "M.safetensors",
                                 provenance={}, caption_channels=16)


# ── install tiers ──────────────────────────────────────────────────────────

def test_install_prefers_a_cached_checkpoint_over_the_network(tmp_path, sidecar_dir, monkeypatch):
    def explode(*a, **k):
        raise AssertionError("install must not touch the network when a .pth is cached")

    monkeypatch.setattr(null_embed, "find_remote_pth", explode)
    model_dir = tmp_path / "SANA1.5_local"
    (model_dir / "checkpoints").mkdir(parents=True)
    y = make_pth(model_dir / "checkpoints" / "SANA1.5_local.pth")
    (model_dir / "transformer").mkdir()
    (model_dir / "transformer" / "config.json").write_text(
        json.dumps({"caption_channels": 16}))

    result = null_embed.install(str(model_dir))

    assert result["method"] == "cache"
    saved = sidecar_dir / "SANA1.5_local.safetensors"
    assert saved.is_file()
    assert torch.equal(load_file(str(saved))[null_embed.SIDECAR_KEY], y)
    assert result["provenance"]["sha256"] == sha(y)
    # provenance keeps the checkpoint coordinates, not just the digest
    assert result["provenance"]["source_key"] == KEY


def test_install_creates_a_missing_target_dir(tmp_path, sidecar_dir):
    source, _ = make_model_dir(tmp_path, "Fresh")
    sidecar_dir.rmdir()   # settings still points at it

    result = null_embed.install(source)

    assert Path(result["path"]).is_file()


def test_install_is_idempotent(tmp_path, sidecar_dir):
    source, _ = make_model_dir(tmp_path, "SanaDup")

    first = null_embed.install(source)
    before = (sidecar_dir / "SanaDup.safetensors").read_bytes()
    again = null_embed.install(source)

    assert (first["method"], again["method"]) == ("cache", "already-present")
    assert (sidecar_dir / "SanaDup.safetensors").read_bytes() == before


def test_install_accepts_an_explicit_pth_path(tmp_path, sidecar_dir, monkeypatch):
    monkeypatch.setattr(null_embed, "expected_caption_channels",
                        lambda source, **kw: 16)
    y = make_pth(tmp_path / "somewhere_else.pth")

    result = null_embed.install("acme/new_sana", pth_path=str(tmp_path / "somewhere_else.pth"))

    assert result["method"] == "cache"
    assert sha(load_file(str(sidecar_dir / "new_sana.safetensors"))[null_embed.SIDECAR_KEY]) == sha(y)


def test_install_copy_from_derives_provenance(sidecar_dir):
    donor = sidecar_dir / "Base.safetensors"
    save_file({null_embed.SIDECAR_KEY: torch.randn(300, 16)}, str(donor))
    null_embed.provenance_path(donor).write_text(json.dumps({"source_repo": "o/base"}))

    result = null_embed.install("acme/sana_finetune_diffusers", copy_from="Base",
                                root=sidecar_dir)

    assert result["method"] == "copy"
    assert result["provenance"]["derived_from"] == "Base.safetensors"
    assert (sidecar_dir / "sana_finetune.safetensors").is_file()
    assert null_embed.probe("acme/sana_finetune_diffusers").exists is True


def test_install_copy_from_checks_the_text_width(tmp_path, sidecar_dir):
    donor = sidecar_dir / "Wide.safetensors"
    save_file({null_embed.SIDECAR_KEY: torch.randn(300, 999)}, str(donor))
    model_dir = tmp_path / "Narrow"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "transformer" / "config.json").write_text(
        json.dumps({"caption_channels": 16}))

    with pytest.raises(null_embed.NullEmbedError, match="not interchangeable"):
        null_embed.install(str(model_dir), copy_from="Wide")


def test_install_copy_from_stays_inside_the_sidecar_dir(tmp_path, sidecar_dir):
    outside = tmp_path / "elsewhere.safetensors"
    outside.write_bytes(b"junk")

    with pytest.raises(null_embed.NullEmbedError):
        null_embed.install("acme/sana", copy_from=str(outside), root=sidecar_dir)


def test_install_explains_a_local_source_with_nothing_to_extract(tmp_path, sidecar_dir):
    empty = tmp_path / "NoPth"
    empty.mkdir()

    with pytest.raises(null_embed.NullEmbedError, match="pth_path"):
        null_embed.install(str(empty))


def test_install_requires_opt_in_for_the_multi_gb_download(sidecar_dir, monkeypatch):
    monkeypatch.setattr(null_embed, "expected_caption_channels",
                        lambda source, **kw: 16)
    monkeypatch.setattr(null_embed, "find_cached_pth", lambda source: None)
    monkeypatch.setattr(null_embed, "find_remote_pth",
                        lambda repos, token=None, stem="": ("o/r", "checkpoints/r.pth", 6_430_666_040))

    def no_range(*a, **k):
        raise null_embed.NullEmbedError("range read failed")

    monkeypatch.setattr(null_embed, "extract_from_repo", no_range)

    with pytest.raises(null_embed.NullEmbedError, match="allow_download"):
        null_embed.install("o/r_diffusers")


def test_install_falls_back_to_download_only_when_allowed(sidecar_dir, monkeypatch):
    root = sidecar_dir
    monkeypatch.setattr(null_embed, "expected_caption_channels",
                        lambda source, **kw: 16)
    monkeypatch.setattr(null_embed, "find_cached_pth", lambda source: None)
    monkeypatch.setattr(null_embed, "find_remote_pth",
                        lambda repos, token=None, stem="": ("o/r", "checkpoints/r.pth", 6_430_666_040))
    monkeypatch.setattr(null_embed, "extract_from_repo",
                        lambda *a, **k: (_ for _ in ()).throw(null_embed.NullEmbedError("nope")))
    pth = root / "downloaded.pth"
    y = make_pth(pth)
    monkeypatch.setattr(null_embed, "_download_pth",
                        lambda repo, path, token=None, progress=None: pth)

    result = null_embed.install("o/r_diffusers", allow_download=True)

    assert result["method"] == "download"
    assert sha(load_file(str(root / "r.safetensors"))[null_embed.SIDECAR_KEY]) == sha(y)
    # The multi-GB checkpoint is not kept: only the 2.7 MB sidecar survives.
    assert not pth.exists()


# ── probe + jobs ───────────────────────────────────────────────────────────

def test_probe_reports_sidecar_and_cached_checkpoint(tmp_path, sidecar_dir):
    model_dir = tmp_path / "Probed"
    (model_dir / "checkpoints").mkdir(parents=True)
    make_pth(model_dir / "checkpoints" / "Probed.pth")
    save_file({null_embed.SIDECAR_KEY: torch.randn(300, 16)},
              str(sidecar_dir / "Probed.safetensors"))

    p = null_embed.probe(str(model_dir))

    assert p.exists and p.stem == "Probed"
    assert p.cached_pth and p.cached_pth.endswith("Probed.pth")
    assert p.size_bytes == (sidecar_dir / "Probed.safetensors").stat().st_size
    assert p.path.endswith("Probed.safetensors")


def test_probe_on_a_missing_directory_is_harmless(sidecar_dir):
    p = null_embed.probe("Efficient-Large-Model/NotHere_diffusers")

    assert p.exists is False and p.provenance is None and p.cached_pth is None
    assert p.repos == ["Efficient-Large-Model/NotHere_diffusers",
                       "Efficient-Large-Model/NotHere"]


def test_list_sidecars_reads_provenance(sidecar_dir):
    a = sidecar_dir / "A.safetensors"
    save_file({null_embed.SIDECAR_KEY: torch.randn(4, 4)}, str(a))
    null_embed.provenance_path(a).write_text(json.dumps({"method": "range"}))

    got = null_embed.list_sidecars()

    assert [s["stem"] for s in got] == ["A"]
    assert got[0]["provenance"]["method"] == "range"


def _wait_until(fn, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if fn():
            return True
        time.sleep(0.01)
    return False


def test_job_runner_publishes_completion_and_blocks_duplicates(tmp_path, sidecar_dir):
    source, _ = make_model_dir(tmp_path, "Jobbed")

    job = null_embed.jobs.start(source)
    assert _wait_until(lambda: job.snapshot()["state"] != "running")
    snap = job.snapshot()
    assert snap["state"] == "done", snap
    assert snap["result"]["method"] == "cache"
    assert snap["elapsed_s"] >= 0

    # A job marked running again must be rejected rather than double-writing.
    null_embed.jobs._jobs[source] = null_embed.Job(source=source)
    with pytest.raises(null_embed.JobBusy):
        null_embed.jobs.start(source)


def test_job_runner_captures_failures(sidecar_dir, monkeypatch):
    def boom(source, **kwargs):
        raise null_embed.NullEmbedError("nope")

    monkeypatch.setattr(null_embed, "install", boom)

    job = null_embed.jobs.start("o/r")
    assert _wait_until(lambda: job.snapshot()["state"] != "running")
    snap = job.snapshot()
    assert snap["state"] == "error"
    assert "nope" in snap["error"]
