"""Unit tests for the Stage-1 BSF activation harvester (diffusers-ui-fmq.3).

CPU-only: dataset sources are exercised against real temp files and a raw
SQLite DB; the harvest loop runs against a fake SANA pipeline whose hooked
block emits tokens whose values encode their spatial position
(``value == patch_y * W + patch_x``), so coordinate recording is verifiable
exactly.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn

from backend.bsf.harvester import (
    ActivationHarvester,
    CompanionCaptionParser,
    FolderCaptionSource,
    GalleryBoardSource,
    HarvestConfig,
    default_txt_parser,
    snap_resolution,
)

LATENT = 4   # fake latent grid is 4x4 => 16 patch tokens
DIM = 3      # fake activation dim


# ---------------------------------------------------------------------------
# Fake pipeline
# ---------------------------------------------------------------------------


class FakeLatentDist:
    def __init__(self, z):
        self._z = z

    def sample(self):
        return self._z


class FakeEncodeOutput:
    def __init__(self, z):
        self.latent_dist = FakeLatentDist(z)


class FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dtype = torch.float32

        class Cfg:
            scaling_factor = 2.0

        self.config = Cfg()

    def encode(self, sample):
        b, _, h, w = sample.shape
        # Fake stride of 8 (real SANA VAE is /32 — the harvester never assumes
        # a stride, it reads shapes from the encoder output).
        return FakeEncodeOutput(torch.zeros(b, 8, h // 8, w // 8))


class PositionEncodingBlock(nn.Module):
    """Target block: output[b, y*W+x, :] = y*W + x, so harvested activation
    values are the fingerprint of their spatial coordinates."""

    def __init__(self):
        super().__init__()
        self.seen_timesteps: list[float] = []

    def forward(self, hidden_states, encoder_hidden_states=None, encoder_attention_mask=None,
                timestep=None, return_dict=True, **kwargs):
        self.seen_timesteps.append(float(timestep.flatten()[0]))
        grid = LATENT * LATENT
        tokens = torch.arange(grid, dtype=hidden_states.dtype).view(1, grid, 1).expand(hidden_states.shape[0], grid, DIM)
        return tokens


class PlainBlock(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([PlainBlock(), PositionEncodingBlock()])

        class Cfg:
            patch_size = 1
            timestep_scale = 1000.0

        self.config = Cfg()

    @property
    def dtype(self):
        return torch.float32


class FakePipeline:
    def __init__(self):
        self.transformer = FakeTransformer()
        self.vae = FakeVAE()


@pytest.fixture()
def fake_pipeline():
    return FakePipeline()


@pytest.fixture()
def images(tmp_path):
    """Six 32x32 RGB PNGs with companion .txt captions."""
    paths = []
    for i in range(6):
        img = Image.new("RGB", (48, 64), color=(i * 30 % 255, 100, 200))
        p = tmp_path / f"pic_{i}.png"
        img.save(p)
        (tmp_path / f"pic_{i}.txt").write_text(f"a photo number {i}\njunk line")
        paths.append(p)
    return paths


def make_harvester(pipeline, tmp_path, resolution=32, patches_per_image=4, **overrides):
    config = HarvestConfig(
        model_source="fake/sana",
        output_dir=tmp_path / "out",
        resolution=resolution,
        patches_per_image=patches_per_image,
        **overrides,
    )
    harvester = ActivationHarvester(pipeline, config)
    # Text encoding is exercised elsewhere; here return dummies of SANA shape.
    harvester.encode_caption = lambda caption: (  # type: ignore[method-assign]
        torch.zeros(1, 5, 8),
        torch.ones(1, 5),
    )
    return harvester, config


# ---------------------------------------------------------------------------
# Helpers / config
# ---------------------------------------------------------------------------


def test_snap_resolution():
    assert snap_resolution(1024) == 1024
    assert snap_resolution(1000) == 992
    assert snap_resolution(10) == 32
    with pytest.raises(ValueError):
        HarvestConfig(model_source="m", timestep_min=0.7, timestep_max=0.3)
    with pytest.raises(ValueError):
        HarvestConfig(model_source="m", patches_per_image=0)


def test_default_txt_parser(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("  first line here\nsecond line\n")
    assert default_txt_parser(f) == "first line here"


# ---------------------------------------------------------------------------
# FolderCaptionSource
# ---------------------------------------------------------------------------


def test_folder_source_pairs_and_missing_captions(tmp_path, images):
    # One image WITHOUT a companion txt, and a non-image decoy.
    Image.new("RGB", (32, 32)).save(tmp_path / "noccaption.jpg")
    (tmp_path / "notes.md").write_text("ignored")

    source = FolderCaptionSource(tmp_path)
    pairs = list(source)
    assert len(pairs) == len(source) == 7
    captions = {p.name: c for p, c in pairs}
    assert captions["pic_0.png"] == "a photo number 0"
    assert captions["pic_5.png"] == "a photo number 5"
    assert captions["noccaption.jpg"] == ""  # fallback, logged


# ---------------------------------------------------------------------------
# CompanionCaptionParser (<<json>> caption files)
# ---------------------------------------------------------------------------


def write_caption(tmp_path, stem, text):
    p = tmp_path / f"{stem}.txt"
    p.write_text(text)
    return p


def test_companion_parser_plain_layout_ignores_label(tmp_path):
    f = write_caption(tmp_path, "a", "\n  plain first line\nsecond line\n")
    assert CompanionCaptionParser()(f) == "plain first line"
    assert CompanionCaptionParser("long")(f) == "plain first line"


def test_companion_parser_json_single_label_needs_no_choice(tmp_path):
    f = write_caption(tmp_path, "a", '<<json>>{"long": "  a sitting cat  "}\n')
    assert CompanionCaptionParser()(f) == "a sitting cat"


def test_companion_parser_json_payload_on_next_line(tmp_path):
    f = write_caption(
        tmp_path, "a", '<<json>>\n{\n  "short": "cat",\n  "long": "a cat on a mat",\n  "tags": ["cat", "mat"]\n}\n'
    )
    assert CompanionCaptionParser("long")(f) == "a cat on a mat"
    assert CompanionCaptionParser("short")(f) == "cat"
    assert CompanionCaptionParser("tags")(f) == "cat, mat"  # list values are joined
    assert CompanionCaptionParser("absent")(f) in {"cat", "a cat on a mat", "cat, mat"}


def test_companion_parser_marker_is_case_insensitive(tmp_path):
    f = write_caption(tmp_path, "a", '<<JSON>>{"only": "x"}')
    assert CompanionCaptionParser()(f) == "x"


def test_companion_parser_multi_label_file_without_label_lists_the_keys(tmp_path):
    f = write_caption(tmp_path, "a", '<<json>>{"short": "x", "long": "y"}')
    with pytest.raises(ValueError, match=r"\['long', 'short'\]"):
        CompanionCaptionParser()(f)


def test_companion_parser_rejects_broken_json(tmp_path):
    f = write_caption(tmp_path, "a", '<<json>>{"short": "x"')
    with pytest.raises(ValueError, match="not valid JSON"):
        CompanionCaptionParser()(f)


def test_companion_parser_rejects_non_object_json(tmp_path):
    f = write_caption(tmp_path, "a", '<<json>>["just", "captions"]')
    with pytest.raises(ValueError, match="JSON object"):
        CompanionCaptionParser()(f)


def test_companion_parser_missing_label_picks_one_randomly_but_stably(tmp_path):
    # No file carries the configured "long" label at all.
    def make(i):
        return write_caption(tmp_path, f"a{i}", f'<<json>>{{"booru": "tag {i}", "detail": "long {i}"}}')

    files = [make(i) for i in range(8)]
    parser = CompanionCaptionParser("long")
    picked = [parser(f) for f in files]

    assert all(c in {f"long {i}", f"tag {i}"} for i, c in enumerate(picked))
    assert len(set(picked)) > 1  # genuinely spread over the available labels
    assert parser.missing_label_files == len(files)
    # Path-seeded: re-parsing the same files (len()/iter() passes, reruns) is a no-op change.
    assert [parser(f) for f in files] == picked


def test_folder_source_json_labels(tmp_path):
    for i, (short, long) in enumerate([("cat", "a cat on a mat"), ("dog", "a dog at the door")]):
        Image.new("RGB", (32, 32)).save(tmp_path / f"pic{i}.jpg")
        (tmp_path / f"pic{i}.txt").write_text(f'<<json>>{{"short": "{short}", "long": "{long}"}}')
    Image.new("RGB", (32, 32)).save(tmp_path / "plain.jpg")
    (tmp_path / "plain.txt").write_text("just a plain caption")

    captions = {p.name: c for p, c in FolderCaptionSource(tmp_path, caption_label="short")}
    assert captions == {"pic0.jpg": "cat", "pic1.jpg": "dog", "plain.jpg": "just a plain caption"}
    assert {p.name: c for p, c in FolderCaptionSource(tmp_path, caption_label="long")} == {
        "pic0.jpg": "a cat on a mat",
        "pic1.jpg": "a dog at the door",
        "plain.jpg": "just a plain caption",
    }
    with pytest.raises(ValueError, match="--caption-label"):
        list(FolderCaptionSource(tmp_path))


def test_folder_source_rejects_label_and_custom_parser(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        FolderCaptionSource(tmp_path, caption_label="long", parse_caption=default_txt_parser)


# ---------------------------------------------------------------------------
# GalleryBoardSource
# ---------------------------------------------------------------------------


def make_gallery_db(tmp_path, board_name="Corpus", board_id="uuid-123", with_missing=False):
    db = tmp_path / "gallery.db"
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE galleries (id INTEGER PRIMARY KEY, board_id TEXT UNIQUE, name TEXT)")
        conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, image_name TEXT, gallery_id INTEGER, prompt TEXT)")
        conn.execute("INSERT INTO galleries VALUES (1, ?, ?)", (board_id, board_name))
        for i in range(3):
            img = Image.new("RGB", (64, 64), (i * 50, 10, 10))
            img.save(images_dir / f"img{i}.jpg")
            conn.execute(
                "INSERT INTO images VALUES (?, ?, 1, ?)", (i + 1, f"img{i}.jpg", f"prompt {i}")
            )
        if with_missing:
            conn.execute("INSERT INTO images VALUES (99, 'gone.jpg', 1, 'ghost')")
    return db, images_dir


def test_gallery_board_source(tmp_path):
    db, images_dir = make_gallery_db(tmp_path)

    by_name = list(GalleryBoardSource(db, images_dir, "Corpus"))
    by_id = list(GalleryBoardSource(f"sqlite+aiosqlite:///{db}", images_dir, "uuid-123"))
    assert by_name == by_id
    assert [c for _, c in by_name] == ["prompt 0", "prompt 1", "prompt 2"]
    assert all(p.exists() for p, _ in by_name)


def test_gallery_board_source_skips_missing_files_and_rejects_unknown_board(tmp_path):
    db, images_dir = make_gallery_db(tmp_path, with_missing=True)
    assert len(GalleryBoardSource(db, images_dir, "Corpus")) == 3  # ghost row skipped

    with pytest.raises(ValueError, match="not found"):
        list(GalleryBoardSource(db, images_dir, "Nope"))
    with pytest.raises(FileNotFoundError):
        list(GalleryBoardSource(tmp_path / "absent.db", images_dir, "Corpus"))


# ---------------------------------------------------------------------------
# Full harvest loop (fake pipeline)
# ---------------------------------------------------------------------------


def test_harvest_shards_metadata_and_coordinates(fake_pipeline, tmp_path, images):
    harvester, config = make_harvester(
        fake_pipeline, tmp_path, shard_size=8, seed=7
    )
    source = FolderCaptionSource(tmp_path)
    pairs = [(p, c) for p, c in source if p.name.startswith("pic_")]  # 6 images x 4 patches

    states = []
    metadata = harvester.run(pairs, progress=states.append)

    # --- metadata.json schema (exactly what fmq.4/fmq.5 read) ---
    out_dir = Path(config.output_dir)
    assert metadata["model_base"] == "sana"
    assert metadata["model_source"] == "fake/sana"
    assert metadata["target_layer"] == "transformer.transformer_blocks.1"  # adapter default? no: int(2*0.65)=1
    assert metadata["d"] == DIM
    assert metadata["patch_grid_h"] == LATENT and metadata["patch_grid_w"] == LATENT
    assert metadata["timestep_range"] == [config.timestep_min, config.timestep_max]
    assert metadata["num_vectors"] == 24
    assert metadata["resolution"] == 32
    on_disk = json.loads((out_dir / "metadata.json").read_text())
    assert on_disk == metadata
    assert len(metadata["images"]) == 6 and all(metadata["images"])

    # --- shard files & sizes ---
    assert metadata["shards"] == ["shard_00000.safetensors", "shard_00001.safetensors", "shard_00002.safetensors"]
    sizes = []
    for name in metadata["shards"]:
        shard = load_file(out_dir / name)
        assert set(shard) == {"activations", "image_idx", "patch_y", "patch_x", "timestep"}
        assert shard["activations"].dtype == torch.float16  # bf16 config stores fp16
        assert shard["patch_y"].dtype == torch.int32
        assert shard["image_idx"].dtype == torch.int64
        assert shard["activations"].shape[1] == DIM
        sizes.append(shard["activations"].shape[0])
        # --- exact coordinate recording: activation value == y*W + x ---
        n = shard["activations"].shape[0]
        expected = shard["patch_y"] * LATENT + shard["patch_x"]
        torch.testing.assert_close(shard["activations"][:, 0].float(), expected.float(), atol=0, rtol=0)
        # timestep rows are within the sampled range
        t = shard["timestep"]
        assert (t >= config.timestep_min - 1e-6).all() and (t <= config.timestep_max + 1e-6).all()
    assert sum(sizes) == 24 and sizes == [8, 8, 8]

    # image_idx references valid positions into the images list, grouped
    shard0 = load_file(out_dir / metadata["shards"][0])
    assert shard0["image_idx"].min() >= 0 and shard0["image_idx"].max() < 6

    # --- transformer got scaled timesteps (t * timestep_scale) ---
    block = fake_pipeline.transformer.transformer_blocks[1]
    assert len(block.seen_timesteps) == 6
    for ts in block.seen_timesteps:
        assert config.timestep_min * 1000 - 1 <= ts <= config.timestep_max * 1000 + 1

    # --- patch subsampling cap & uniqueness (16 grid positions -> 4 kept) ---
    all_vectors = torch.cat([load_file(out_dir / s)["activations"] for s in metadata["shards"]])
    assert all_vectors.shape == (24, DIM)


def test_harvest_subsampling_capped_at_grid_size(fake_pipeline, tmp_path, images):
    harvester, _ = make_harvester(fake_pipeline, tmp_path, patches_per_image=100, seed=3)
    tokens = torch.arange(16).view(16, 1).repeat(1, DIM)
    coords = torch.cartesian_prod(torch.arange(4), torch.arange(4))
    sel_tokens, sel_y, sel_x, local = harvester.subsample_patches(tokens, coords)
    assert sel_tokens.shape[0] == 16          # capped at n, not padded to 100
    assert len(local) == 16 and len(set(local)) == 16
    torch.testing.assert_close(sel_y * 4 + sel_x, sel_tokens[:, 0].long(), atol=0, rtol=0)


def test_harvest_seed_determinism(fake_pipeline, tmp_path, images):
    def run_once(seed):
        h, cfg = make_harvester(fake_pipeline, tmp_path / f"seeded_{seed}", seed=seed)
        meta = h.run([(tmp_path / f"pic_{i}.png", f"c{i}") for i in range(6)])
        vecs = torch.cat([load_file(Path(cfg.output_dir) / s)["activations"] for s in meta["shards"]])
        times = torch.cat([load_file(Path(cfg.output_dir) / s)["timestep"] for s in meta["shards"]])
        return meta["images"], vecs, times  # shuffle order + sampled t + patch picks

    paths1, v1, t1 = run_once(11)
    paths2, v2, t2 = run_once(11)
    assert paths1 == paths2
    torch.testing.assert_close(v1, v2, atol=0, rtol=0)
    torch.testing.assert_close(t1, t2, atol=0, rtol=0)

    paths3, v3, t3 = run_once(12)
    assert not torch.equal(t1, t3)  # different seed -> different sampling trajectory


def test_harvest_max_images_and_empty_source(fake_pipeline, tmp_path, images):
    harvester, _ = make_harvester(fake_pipeline, tmp_path)
    pairs = [(tmp_path / f"pic_{i}.png", f"c{i}") for i in range(6)]
    meta = harvester.run(pairs, max_images=2)
    assert meta["num_vectors"] == 8 and len(meta["images"]) == 2

    with pytest.raises(ValueError, match="no \\(image, caption\\) pairs"):
        harvester.run([])


def test_harvest_respects_explicit_target_layer(fake_pipeline, tmp_path, images):
    harvester, _ = make_harvester(fake_pipeline, tmp_path, target_layer="transformer.transformer_blocks.0")
    assert harvester.resolve_target_layer() == "transformer.transformer_blocks.0"
    with pytest.raises(ValueError):
        harvester.adapter.resolve_module(fake_pipeline, "transformer.transformer_blocks.9")
