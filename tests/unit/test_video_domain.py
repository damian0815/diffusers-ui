"""Unit tests for core video domain types, capabilities, validation, and DB migrations (diffusers-ui-dok.1)."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

from backend.domain import (
    CriticalParams,
    GenerationParams,
    VALID_QUANTIZATIONS,
    make_params,
)
from backend.gallery.db import _apply_inline_migrations
from backend.model_registry.bases import (
    BASE_SPECS,
    BaseCapabilities,
    BaseSpec,
    spec_for,
    spec_to_public_dict,
    video_frames_conflict_error,
)
from backend.pipeline.batcher import get_critical_params
from backend.render_backend.protocol import BatchCompletedEvent, CompletedGeneration


def test_generation_params_and_completed_generation_video_fields():
    params = make_params(num_frames=49, fps=24)
    assert isinstance(params, GenerationParams)
    assert params.num_frames == 49
    assert params.fps == 24

    comp = CompletedGeneration(
        item_id=1,
        media_type="video",
        video_bytes=b"\x00\x00\x00\x18ftypmp42",
        num_frames=49,
        fps=24,
    )
    evt = BatchCompletedEvent(images=[comp])
    assert evt.images[0].media_type == "video"
    assert evt.images[0].num_frames == 49
    assert evt.images[0].fps == 24


def test_valid_quantizations_includes_fp8_int8():
    assert "fp8_int8" in VALID_QUANTIZATIONS
    assert {"int8", "int4", "fp8_int8", None}.issubset(VALID_QUANTIZATIONS)


def test_critical_params_splits_on_num_frames_and_fps():
    p1 = make_params(num_frames=49, fps=24)
    p2 = make_params(num_frames=81, fps=24)
    p3 = make_params(num_frames=49, fps=16)
    p4 = make_params(num_frames=49, fps=24)

    cp1 = get_critical_params(p1)
    assert isinstance(cp1, CriticalParams)
    assert cp1 == get_critical_params(p4)
    assert cp1 != get_critical_params(p2)
    assert cp1 != get_critical_params(p3)


def test_base_spec_public_dict_includes_video_capability_fields():
    d = spec_to_public_dict(spec_for("sdxl"))
    caps = d["capabilities"]
    assert caps["mediaType"] == "image"
    assert caps["frameStep"] == 4
    assert caps["frameOffset"] == 1
    assert caps["defaultFrames"] is None
    assert caps["defaultFps"] is None


@pytest.mark.parametrize("frames", [1, 5, 17, 33, 49, 65, 81, 121])
def test_video_frames_validation_accepts_4k_plus_1(monkeypatch, frames):
    video_spec = BaseSpec(
        id="_test_video",
        label="Test Video",
        badge_label="Test Video",
        capabilities=BaseCapabilities(
            resolution_step=32, preview_variant=None, scheduler_swap=False,
            step_callback=True, compel=False, cfg_rescale=False,
            fp16_autocast=False, img2img=True, loras=True, merges=False,
            quantization=True, media_type="video", frame_step=4, frame_offset=1,
            default_frames=49, default_fps=24,
        ),
        img2img_impl="first_frame",
    )
    monkeypatch.setitem(BASE_SPECS, "_test_video", video_spec)
    assert video_frames_conflict_error("_test_video", frames) is None


@pytest.mark.parametrize("frames", [0, -3, 2, 20, 48, 50, 80])
def test_video_frames_validation_rejects_invalid_counts(monkeypatch, frames):
    video_spec = BaseSpec(
        id="_test_video",
        label="Test Video",
        badge_label="Test Video",
        capabilities=BaseCapabilities(
            resolution_step=32, preview_variant=None, scheduler_swap=False,
            step_callback=True, compel=False, cfg_rescale=False,
            fp16_autocast=False, img2img=True, loras=True, merges=False,
            quantization=True, media_type="video", frame_step=4, frame_offset=1,
            default_frames=49, default_fps=24,
        ),
        img2img_impl="first_frame",
    )
    monkeypatch.setitem(BASE_SPECS, "_test_video", video_spec)
    err = video_frames_conflict_error("_test_video", frames)
    assert err is not None
    assert "4*k + 1" in err


def test_inline_migrations_add_video_columns():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE images (id INTEGER PRIMARY KEY, image_name VARCHAR)"))
        conn.execute(text("CREATE TABLE queue_items (id INTEGER PRIMARY KEY, item_id INTEGER)"))
        _apply_inline_migrations(conn)
        # Idempotent second run
        _apply_inline_migrations(conn)

        img_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(images)"))}
        q_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(queue_items)"))}

    assert {"media_type", "num_frames", "fps"}.issubset(img_cols)
    assert {"num_frames", "fps"}.issubset(q_cols)
