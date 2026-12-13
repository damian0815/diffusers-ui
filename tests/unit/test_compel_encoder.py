"""Unit tests for backend/pipeline/compel_encoder.py."""
import compel
import pytest
import torch

from backend.pipeline.compel_encoder import (
    apply_sana_trained_null,
    build_prompt_embeds,
    build_sana_prompt_embeds,
    build_sana_prompt_embeds_native,
    build_zimage_prompt_embeds,
)


class FakeConditioning:
    """Shaped like compel's LabelledConditioning."""

    def __init__(
        self,
        embeds,
        negative_embeds,
        attention_mask=None,
        negative_attention_mask=None,
        pooled_embeds=None,
        negative_pooled_embeds=None,
    ):
        self.embeds = embeds
        self.negative_embeds = negative_embeds
        self.attention_mask = attention_mask
        self.negative_attention_mask = negative_attention_mask
        self.pooled_embeds = pooled_embeds
        self.negative_pooled_embeds = negative_pooled_embeds


@pytest.fixture
def fake_compel(monkeypatch):
    """Replace compel.CompelForSana with a stub that records its call args."""
    state = {"prompts": None, "neg_prompts": None}

    class FakeCompelForSana:
        def __init__(self, pipe):
            self.pipe = pipe

        def __call__(self, prompts, negative_prompt=None):
            state["prompts"] = prompts
            state["neg_prompts"] = negative_prompt
            return FakeConditioning(
                embeds="embeds-tensor",
                negative_embeds="neg-embeds-tensor",
                attention_mask="mask-tensor",
                negative_attention_mask="neg-mask-tensor",
            )

    monkeypatch.setattr(compel, "CompelForSana", FakeCompelForSana)
    return state


@pytest.fixture
def fake_prompt_wrappers(monkeypatch):
    """Replace CompelForSD / CompelForSDXL with stubs that record their args."""
    state = {"sd": None, "sdxl": None}

    class FakeWrapper:
        def __init__(self, kind, pipe):
            self.kind = kind
            self.pipe = pipe

        def __call__(self, prompts, negative_prompt=None):
            state[self.kind] = {
                "pipeline": self.pipe,
                "prompts": prompts,
                "negative_prompt": negative_prompt,
            }
            return FakeConditioning(
                embeds=f"{self.kind}-embeds",
                negative_embeds=f"{self.kind}-neg-embeds",
                pooled_embeds=f"{self.kind}-pooled",
                negative_pooled_embeds=f"{self.kind}-neg-pooled",
            )

    class FakeCompelForSD(FakeWrapper):
        def __init__(self, pipe):
            super().__init__("sd", pipe)

    class FakeCompelForSDXL(FakeWrapper):
        def __init__(self, pipe):
            super().__init__("sdxl", pipe)

    monkeypatch.setattr(compel, "CompelForSD", FakeCompelForSD)
    monkeypatch.setattr(compel, "CompelForSDXL", FakeCompelForSDXL)
    return state


def test_build_sana_prompt_embeds_maps_conditioning_keys(fake_compel):
    kwargs = build_sana_prompt_embeds("fake-pipeline", ["a cat"], ["blur"])

    assert kwargs == {
        "prompt": None,
        "negative_prompt": None,
        "prompt_embeds": "embeds-tensor",
        "negative_prompt_embeds": "neg-embeds-tensor",
        "prompt_attention_mask": "mask-tensor",
        "negative_prompt_attention_mask": "neg-mask-tensor",
    }


def test_build_sana_prompt_embeds_forwards_prompt_strings_as_none(fake_compel):
    """SanaPAGPipeline.__call__ defaults negative_prompt to '' — the embeds
    path must override it with None or diffusers raises
    "Cannot forward both negative_prompt and negative_prompt_embeds"."""
    kwargs = build_sana_prompt_embeds("fake-pipeline", ["a cat"], [""])

    assert kwargs["prompt"] is None
    assert kwargs["negative_prompt"] is None


def test_build_sana_prompt_embeds_passes_batched_lists(fake_compel):
    prompts = ["a cat", "a dog", "a bird"]
    neg_prompts = ["blur", "noise", "text"]

    build_sana_prompt_embeds("fake-pipeline", prompts, neg_prompts)

    assert fake_compel["prompts"] == prompts
    assert fake_compel["neg_prompts"] == neg_prompts


def test_build_prompt_embeds_sd1_and_sd2_use_compel_for_sd(fake_prompt_wrappers):
    """SD 1.x and 2.x share a single text encoder, encoded by CompelForSD."""
    prompts = ["a cat", "a very long description of a dog"]
    neg_prompts = ["blur", "noise"]

    kwargs = build_prompt_embeds(
        "fake-pipeline", prompts, neg_prompts, is_sdxl=False
    )

    assert kwargs == {
        "prompt_embeds": "sd-embeds",
        "negative_prompt_embeds": "sd-neg-embeds",
    }
    assert fake_prompt_wrappers["sd"] == {
        "pipeline": "fake-pipeline",
        "prompts": prompts,
        "negative_prompt": neg_prompts,
    }
    assert fake_prompt_wrappers["sdxl"] is None


def test_build_prompt_embeds_sdxl_uses_compel_for_sdxl_with_pooled(fake_prompt_wrappers):
    prompts = ["a cat", "a dog"]
    neg_prompts = ["blur", "noise"]

    kwargs = build_prompt_embeds(
        "fake-pipeline", prompts, neg_prompts, is_sdxl=True
    )

    assert kwargs == {
        "prompt_embeds": "sdxl-embeds",
        "negative_prompt_embeds": "sdxl-neg-embeds",
        "pooled_prompt_embeds": "sdxl-pooled",
        "negative_pooled_prompt_embeds": "sdxl-neg-pooled",
    }
    assert fake_prompt_wrappers["sdxl"]["prompts"] == prompts
    assert fake_prompt_wrappers["sdxl"]["negative_prompt"] == neg_prompts
    assert fake_prompt_wrappers["sd"] is None


# ── Z-Image (Qwen3, compel>=2.7) — diffusers-ui-xt4 ─────────────────────────


class _FakeZImageConditioning:
    """Shaped like CompelForZImage's LabelledConditioning: LIST-of-tensor rows
    (unpadded, pad-trimmed), no attention masks — what ZImagePipeline encodes
    internally and what its __call__ consumes."""

    def __init__(self):
        self.embeds = [torch.zeros(5, 8), torch.zeros(7, 8)]
        self.negative_embeds = [torch.zeros(4, 8), torch.zeros(4, 8)]


def test_build_zimage_prompt_embeds_maps_list_form_rows(monkeypatch):
    seen = {}
    cond = _FakeZImageConditioning()

    def fake_wrapper(pipe):
        seen["pipe"] = pipe

        def _call(prompts, negative_prompt=None):
            seen["prompts"] = prompts
            seen["negative_prompt"] = negative_prompt
            return cond

        return _call

    monkeypatch.setattr(compel, "CompelForZImage", fake_wrapper)

    prompts = ["a cat++", "a dog"]
    neg_prompts = ["blurry", ""]
    kwargs = build_zimage_prompt_embeds("fake-pipeline", prompts, neg_prompts)

    assert seen["pipe"] == "fake-pipeline"
    assert seen["prompts"] == prompts
    assert seen["negative_prompt"] == neg_prompts
    # rows handed through verbatim (list of tensors, NOT a stacked batch)
    assert kwargs["prompt_embeds"] is cond.embeds
    assert kwargs["negative_prompt_embeds"] is cond.negative_embeds
    # strings suppressed so __call__ skips its own encoding
    assert kwargs["prompt"] is None
    assert kwargs["negative_prompt"] is None
    # no masks: ZImagePipeline derives nothing from them (it pads+trims itself)
    assert not any("attention_mask" in k for k in kwargs)


# ── trained CFG null (y_embedding) override — diffusers-ui-vus ──────────────


def _make_kwargs(b=3, seq=8, channels=16, seed=0):
    """Plausible CompelForSana output: pos/neg embeds padded to one seq len."""
    g = torch.Generator().manual_seed(seed)
    prompt_embeds = torch.randn(b, seq, channels, generator=g)
    negative_prompt_embeds = torch.randn(b, seq, channels, generator=g)
    prompt_attention_mask = torch.ones(b, seq, dtype=torch.long)
    prompt_attention_mask[:, seq // 2:] = 0
    negative_attention_mask = torch.ones(b, seq, dtype=torch.long)
    return {
        "prompt_embeds": prompt_embeds,
        "negative_prompt_embeds": negative_prompt_embeds,
        "prompt_attention_mask": prompt_attention_mask,
        "negative_prompt_attention_mask": negative_attention_mask,
    }


def test_apply_sana_trained_null_overrides_only_blank_negative_rows():
    kwargs = _make_kwargs()
    orig_neg = kwargs["negative_prompt_embeds"].clone()
    y_null = torch.randn(300, 16)

    apply_sana_trained_null(kwargs, y_null, ["", "watermark", "  "])

    # rows 0 and 2 blank → replaced with the y_embedding prefix...
    for row in (0, 2):
        assert torch.equal(kwargs["negative_prompt_embeds"][row], y_null[:8])
        # ...and their negative mask becomes the positive mask row
        assert torch.equal(
            kwargs["negative_prompt_attention_mask"][row],
            kwargs["prompt_attention_mask"][row],
        )
    # row 1 has a real negative → untouched, incl. its mask
    assert torch.equal(kwargs["negative_prompt_embeds"][1], orig_neg[1])
    assert kwargs["negative_prompt_attention_mask"][1].sum() == 8


def test_apply_sana_trained_null_tiles_short_buffer():
    """seq longer than the null grid: tile it, then slice to the seq len."""
    kwargs = _make_kwargs(seq=8)
    y_null = torch.randn(3, 16)

    apply_sana_trained_null(kwargs, y_null, [""])

    expected = torch.cat([y_null, y_null, y_null, y_null])[:8]
    assert torch.equal(kwargs["negative_prompt_embeds"][0], expected)


def test_apply_sana_trained_null_casts_to_embeds_dtype():
    kwargs = _make_kwargs()
    kwargs["prompt_embeds"] = kwargs["prompt_embeds"].to(torch.bfloat16)
    kwargs["negative_prompt_embeds"] = kwargs["negative_prompt_embeds"].to(torch.bfloat16)
    y_null = torch.randn(300, 16)  # sidecars load as fp32

    apply_sana_trained_null(kwargs, y_null, [""])

    row = kwargs["negative_prompt_embeds"][0]
    assert row.dtype == torch.bfloat16
    assert torch.equal(row, y_null[:8].to(torch.bfloat16))


def test_apply_sana_trained_null_skips_rows_that_chose_empty_string():
    """Per-generation switch (diffusers-ui-gs7): a blank negative only becomes the
    trained null when that item asked for it."""
    kwargs = _make_kwargs(b=3, seq=8)
    orig_neg = kwargs["negative_prompt_embeds"].clone()
    y_null = torch.randn(300, 16)

    apply_sana_trained_null(
        kwargs, y_null, ["", "", "watermark"], [True, False, True]
    )

    # row 0: blank + trained → swapped
    assert torch.equal(kwargs["negative_prompt_embeds"][0], y_null[:8])
    assert torch.equal(
        kwargs["negative_prompt_attention_mask"][0],
        kwargs["prompt_attention_mask"][0],
    )
    # row 1: blank but chose the encoded "" → left as Compel produced it
    assert torch.equal(kwargs["negative_prompt_embeds"][1], orig_neg[1])
    # row 2: a real negative is untouched regardless of the flag
    assert torch.equal(kwargs["negative_prompt_embeds"][2], orig_neg[2])


def test_apply_sana_trained_null_all_empty_flags_is_a_noop():
    kwargs = _make_kwargs()
    snapshot = {k: v.clone() for k, v in kwargs.items()}

    apply_sana_trained_null(kwargs, torch.randn(300, 16), ["", ""], [False, False])

    for key, value in kwargs.items():
        assert torch.equal(value, snapshot[key])


def test_apply_sana_trained_null_noops_without_null_or_blanks():
    kwargs = _make_kwargs()
    snapshot = {k: v.clone() for k, v in kwargs.items()}

    apply_sana_trained_null(kwargs, None, ["", ""])          # no sidecar
    apply_sana_trained_null(kwargs, torch.randn(300, 16), ["a", "b"])  # no blanks

    for key, value in kwargs.items():
        assert torch.equal(value, snapshot[key])


def test_build_sana_prompt_embeds_uses_pipeline_attached_null(monkeypatch):
    """The `_sana_null_embed` attribute set by the loader must flow into the kwargs."""
    fake = FakeConditioning(
        embeds=torch.zeros(2, 4, 8),
        negative_embeds=torch.ones(2, 4, 8),
        attention_mask=torch.ones(2, 4, dtype=torch.long),
        negative_attention_mask=torch.ones(2, 4, dtype=torch.long),
    )
    monkeypatch.setattr(compel, "CompelForSana", lambda pipe: lambda *a, **k: fake)

    class FakePipe:
        _sana_null_embed = torch.arange(300 * 8, dtype=torch.float32).reshape(300, 8)

    kwargs = build_sana_prompt_embeds(FakePipe(), ["a cat", "a dog"], ["", "ugly"])

    y = FakePipe._sana_null_embed
    assert torch.equal(kwargs["negative_prompt_embeds"][0], y[:4])
    assert torch.equal(kwargs["negative_prompt_embeds"][1], torch.ones(4, 8))


def test_build_sana_prompt_embeds_honours_per_item_null_choice(monkeypatch):
    """The worker passes one flag per batch row (diffusers-ui-gs7): the row that
    chose the empty string keeps its encoded "" negative."""
    fake = FakeConditioning(
        embeds=torch.zeros(2, 4, 8),
        negative_embeds=torch.ones(2, 4, 8),
        attention_mask=torch.ones(2, 4, dtype=torch.long),
        negative_attention_mask=torch.ones(2, 4, dtype=torch.long),
    )
    monkeypatch.setattr(compel, "CompelForSana", lambda pipe: lambda *a, **k: fake)

    class FakePipe:
        _sana_null_embed = torch.arange(300 * 8, dtype=torch.float32).reshape(300, 8)

    y = FakePipe._sana_null_embed
    kwargs = build_sana_prompt_embeds(FakePipe(), ["a cat", "a dog"], ["", ""], [True, False])

    assert torch.equal(kwargs["negative_prompt_embeds"][0], y[:4])
    assert torch.equal(kwargs["negative_prompt_embeds"][1], torch.ones(4, 8))


def test_build_sana_prompt_embeds_native_precomputes_and_overrides(monkeypatch):
    """Compel off must still get the trained null (diffusers-ui-gs7): the native
    builder calls pipeline.encode_prompt and overrides only opted-in blank rows."""
    calls = {}

    class FakePipe:
        _execution_device = "cpu"
        _sana_null_embed = torch.arange(300 * 8, dtype=torch.float32).reshape(300, 8)

        def encode_prompt(self, prompt, do_cfg, *, negative_prompt=None,
                          num_images_per_prompt=1, device=None, clean_caption=False,
                          max_sequence_length=300, complex_human_instruction=None):
            calls.update(prompt=prompt, do_cfg=do_cfg, negative_prompt=negative_prompt,
                         nipp=num_images_per_prompt, device=device,
                         max_sequence_length=max_sequence_length,
                         complex_human_instruction=complex_human_instruction)
            b = len(prompt)
            return (torch.zeros(b, 8, 8), torch.ones(b, 8, dtype=torch.long),
                    torch.ones(b, 8, 8), torch.ones(b, 8, dtype=torch.long))

        def _text_preprocessing(self, prompts, clean_caption=False):
            return prompts

    kwargs = build_sana_prompt_embeds_native(
        FakePipe(), ["a cat", "a dog"], ["", ""], [True, False], guidance_scale=6.0)

    # the pipeline's own encoding is reused, with __call__-equivalent arguments
    assert calls["do_cfg"] is True and calls["nipp"] == 1
    assert calls["device"] == "cpu" and calls["max_sequence_length"] == 300
    assert calls["complex_human_instruction"] is None
    assert calls["negative_prompt"] == ["", ""]
    # row 0 opted into the trained null, row 1 kept the encoded ""
    y = FakePipe._sana_null_embed
    assert torch.equal(kwargs["negative_prompt_embeds"][0], y[:8])
    assert torch.equal(kwargs["negative_prompt_attention_mask"][0],
                       kwargs["prompt_attention_mask"][0])
    assert torch.equal(kwargs["negative_prompt_embeds"][1], torch.ones(8, 8))
    # strings suppressed so __call__ does not re-encode
    assert kwargs["prompt"] is None and kwargs["negative_prompt"] is None


def test_build_sana_prompt_embeds_native_without_cfg_has_no_negative_branch():
    """guidance_scale <= 1 → the pipeline produces no uncond embeddings; the
    override must be skipped instead of touching None."""
    class FakePipe:
        _execution_device = "cpu"
        _sana_null_embed = torch.zeros(300, 8)

        def encode_prompt(self, prompt, do_cfg, **kwargs):
            b = len(prompt)
            ones = torch.ones(b, 8, 8)
            masks = torch.ones(b, 8, dtype=torch.long)
            if not do_cfg:
                return torch.zeros(b, 8, 8), masks, None, None
            return torch.zeros(b, 8, 8), masks, ones, ones

    kwargs = build_sana_prompt_embeds_native(
        FakePipe(), ["a cat"], [""], [True], guidance_scale=0.0)

    assert kwargs["negative_prompt_embeds"] is None
    assert kwargs["negative_prompt_attention_mask"] is None


def test_build_sana_prompt_embeds_native_warns_when_no_sidecar_attached(caplog):
    class FakePipe:
        _execution_device = "cpu"

        def encode_prompt(self, prompt, do_cfg, **kwargs):
            b = len(prompt)
            return (torch.zeros(b, 8, 8), torch.ones(b, 8, dtype=torch.long),
                    torch.ones(b, 8, 8), torch.ones(b, 8, dtype=torch.long))

    with caplog.at_level("WARNING"):
        build_sana_prompt_embeds_native(FakePipe(), ["a cat"], [""], [True],
                                        guidance_scale=6.0)
    assert "y_embedding" in caplog.text


def test_build_sana_prompt_embeds_warns_when_no_sidecar_attached(monkeypatch, caplog):
    """Requesting the trained null without a recovered y_embedding must be loud,
    not a silent downgrade to the encoded empty string."""
    fake = FakeConditioning(
        embeds=torch.zeros(1, 4, 8),
        negative_embeds=torch.ones(1, 4, 8),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        negative_attention_mask=torch.ones(1, 4, dtype=torch.long),
    )
    monkeypatch.setattr(compel, "CompelForSana", lambda pipe: lambda *a, **k: fake)

    class FakePipe:  # no _sana_null_embed — sidecar missing for this model
        pass

    with caplog.at_level("WARNING"):
        build_sana_prompt_embeds(FakePipe(), ["a cat"], [""], [True])
    assert "y_embedding" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        build_sana_prompt_embeds(FakePipe(), ["a cat"], [""], [False])
    assert caplog.text == ""
