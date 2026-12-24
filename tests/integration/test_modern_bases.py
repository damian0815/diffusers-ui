"""Parametrized contract suite for EVERY loader_kind == "modern" base
(diffusers-ui-hrp.4). The suite is driven entirely by the BaseSpec rows:
install/scan/quantization/worker-generation/cancel/resubmit contracts are
verified for openmoss, krea2, zimage — and automatically for any future
modern base added to BASE_SPECS. No real model downloads anywhere:
from_pretrained is monkeypatched and the pipelines are spec-shaped fakes.
"""
import asyncio
import contextlib
import json
import time

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import torch
from PIL import Image as PILImage

from diffusers import DiffusionPipeline

from backend.config import settings
from backend.domain import ItemStatus, ModelEntry, QueueItem, make_params
from backend.model_registry.bases import all_base_specs, spec_for, spec_to_public_dict
from backend.model_registry.loader import PipelineLoader, PipelineLoadError
from backend.pipeline.worker import PipelineWorker

MODERN_SPECS = [s for s in all_base_specs() if s.loader_kind == "modern"]
MODERN_IDS = [s.id for s in MODERN_SPECS]


# ── spec-driven fake pipeline ──────────────────────────────────────────────

class ContractScheduler:
    def __init__(self, num_steps: int = 4):
        self.timesteps = list(range(num_steps))
        self.config = {"class_name": "ContractScheduler"}

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls()

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        self.timesteps = list(range(num_inference_steps or len(self.timesteps)))

    def step(self, model_output, timestep, sample, **kwargs):
        return SimpleNamespace(prev_sample=sample)


class ContractPipeline:
    """Minimal modern DiT pipeline enforcing its BaseSpec's contract the way
    the real Krea2 / MOSS-Image / Z-Image pipelines do:

    * __call__ kwarg allow-list — SD-era knobs the repo rejects raise TypeError
    * width/height must be multiples of capabilities.resolution_step
    * the per-step hook is callback_on_step_end iff capabilities.step_callback,
      otherwise scheduler.step is the only hook point (cancel wrapper path)
    """

    def __init__(self, spec):
        self.spec = spec
        caps = spec.capabilities
        self.allowed = {
            "prompt", "width", "height",
            "num_inference_steps", "guidance_scale", "generator",
        }
        # Flux2KleinPipeline.__call__ has NO negative_prompt kwarg at all
        # (diffusers-ui-2xi.3) — exactly like the real pipeline, passing one
        # here must TypeError.
        if caps.negative_prompt:
            self.allowed |= {"negative_prompt"}
        # img2img kwargs follow the declared mode (diffusers-ui-2xi.2): the
        # real Flux2KleinPipeline __call__ accepts image= but has NO strength
        # parameter at all — passing one must be as fatal here as it is live.
        if caps.img2img:
            self.allowed |= {"image"}
            if spec.img2img_impl != "reference_edit":
                self.allowed |= {"strength"}
        if caps.compel:
            # the real pipeline accepts precomputed embeds (Z-Image: a LIST of
            # unpadded row tensors, no attention masks — diffusers-ui-xt4)
            self.allowed |= {"prompt_embeds", "negative_prompt_embeds"}
        if caps.step_callback:
            self.allowed |= {"callback_on_step_end",
                             "callback_on_step_end_tensor_inputs"}
        self.scheduler = ContractScheduler()
        self.last_kwargs: dict | None = None
        self.mid_run = None          # callable(step_index) — test hook
        # LoRA surface follows the spec's route (diffusers-ui-pg6): native
        # pipelines expose the LoraPipeline mixin methods; openmoss has NO
        # pipeline-level LoRA API and its ModelMixin transformer is the only
        # injection target.
        self.lora_calls: list[tuple] = []

        def _record(tag):
            def _f(*a, **k):
                self.lora_calls.append((tag, a, k))
            return _f

        if caps.loras:
            if spec.lora_target == "pipeline":
                self.load_lora_weights = _record("pipeline.load_lora_weights")
                self.enable_lora = _record("pipeline.enable_lora")
                self.set_adapters = _record("pipeline.set_adapters")
                self.unload_lora_weights = _record("pipeline.unload_lora_weights")
            else:
                self.transformer = SimpleNamespace(
                    load_lora_adapter=_record("transformer.load_lora_adapter"),
                    enable_lora=_record("transformer.enable_lora"),
                    set_adapters=_record("transformer.set_adapters"),
                    unload_lora=_record("transformer.unload_lora"),
                )

    def __call__(self, **kwargs):
        extra = set(kwargs) - self.allowed
        if extra:
            raise TypeError(
                "__call__() got unexpected keyword arguments: "
                f"{sorted(extra)}"
            )
        step = self.spec.capabilities.resolution_step
        for dim in ("width", "height"):
            if kwargs.get(dim, 0) % step:
                raise ValueError(f"{dim} must be a multiple of {step}")
        self.last_kwargs = kwargs
        self.scheduler.set_timesteps(kwargs.get("num_inference_steps"))
        cb = kwargs.get("callback_on_step_end")
        latents = torch.zeros(1, 16, 8, 8)
        for i, t in enumerate(self.scheduler.timesteps):
            if self.mid_run is not None:
                self.mid_run(i)
            if cb is not None:
                cb(self, i, t, {"latents": latents})
            else:
                # the worker's cancel wrapper (step_callback=False) rides here
                latents = self.scheduler.step(None, t, latents).prev_sample
        gen = kwargs.get("generator")
        n_images = len(gen) if isinstance(gen, (list, tuple)) else 1
        return SimpleNamespace(images=[
            PILImage.new("RGB", (kwargs["width"], kwargs["height"]), "white")
            for _ in range(n_images)
        ])


def _stub_compel_encoder(monkeypatch, spec):
    """Contract fakes carry no tokenizer/text_encoder, so the real Compel
    wrappers cannot run here — the builder itself is unit-tested
    (test_compel_encoder) and Compel is tested upstream. Bases that declare
    compel=True get their worker-side builder stubbed with the exact row-list
    shape the pipeline contract expects (diffusers-ui-xt4)."""
    if not spec.capabilities.compel:
        return
    builders = {"zimage": "build_zimage_prompt_embeds"}

    def _stub(pipe, prompts, neg_prompts):
        return {
            "prompt": None,
            "negative_prompt": None,
            "prompt_embeds": [torch.zeros(4, 8) for _ in prompts],
            "negative_prompt_embeds": [torch.zeros(4, 8) for _ in neg_prompts],
        }

    monkeypatch.setattr(f"backend.pipeline.worker.{builders[spec.id]}", _stub)


def _bare_worker(tmp_path, monkeypatch, spec, pipeline=None):
    """PipelineWorker with mocked queue/registry/loader/broadcaster (no DB,
    no GPU) — same harness as test_base_wiring / test_openmoss_worker."""
    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    _stub_compel_encoder(monkeypatch, spec)
    worker = PipelineWorker(
        queue=MagicMock(), registry=MagicMock(),
        loader=MagicMock(), broadcaster=MagicMock(),
        session_factory=None, default_board_id=None,
    )
    for name in ("mark_failed", "mark_processing", "mark_completed", "mark_cancelled"):
        setattr(worker._queue, name, AsyncMock())
    worker._broadcaster.broadcast_event = AsyncMock()
    worker._broadcaster.broadcast = AsyncMock()
    entry = ModelEntry(key="mk", name=f"{spec.id} model", base=spec.id,
                       source="org/repo", source_type="hf_repo_id")
    worker._registry.get.return_value = entry
    worker._loader.load.return_value = pipeline or ContractPipeline(spec)
    return worker


def _item(**overrides) -> QueueItem:
    return QueueItem(params=make_params(model_key="mk", **overrides))


# ── the suite must actually cover the known modern bases ──────────────────

def test_suite_covers_all_known_modern_bases():
    assert {"krea2", "openmoss", "zimage", "flux2_klein"} <= set(MODERN_IDS)


def test_zimage_is_a_pure_decl_entry():
    """The epic's proof: zimage needed ZERO other production files. (The Compel
    route added later, diffusers-ui-xt4, is still declarative at the base level:
    the caps flip here plus shared rows in capabilities._PROMPT_ENCODERS and the
    compel_encoder builder — no worker branches on the base id.)"""
    z = spec_for("zimage")
    assert z.loader_kind == "modern"
    assert z.class_names == ("ZImagePipeline",)
    assert z.variant_defaults[0].substring == "turbo"
    public = spec_to_public_dict(z)
    assert public["capabilities"]["resolutionStep"] == 16
    assert public["capabilities"]["quantization"] is True


# ── worker generation contract (per modern base) ──────────────────────────

@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_generation_call_contract(tmp_path, monkeypatch, spec):
    caps = spec.capabilities
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)

    # preview must never be attempted for bases without a preview_variant;
    # every base WITH one (zimage "taef1", openmoss "taef2", krea2 "taew21"
    # — diffusers-ui-j2a) decodes through latents_to_preview_image with the
    # live pipeline handed over; step_callback=False bases emit from the
    # combined scheduler wrapper (so exactly ONE wrap exists at a time)
    preview_calls: list = []
    monkeypatch.setattr(
        "backend.pipeline.worker.latents_to_preview_image",
        lambda *a, **k: preview_calls.append(k),
    )

    item = _item(width=500, height=600, steps=4, sampler="euler_a",
                 cfg=0.0, prediction_type="v_prediction",
                 cfg_rescale_multiplier=0.7)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False

    kw = pipe.last_kwargs
    assert kw["width"] % caps.resolution_step == 0
    assert kw["height"] % caps.resolution_step == 0
    assert (kw["width"], kw["height"]) == (496, 608)   # rounded from 500x600
    # cfg=0.0 (Turbo convention) is forwarded UNCHANGED — never clamped
    assert kw["guidance_scale"] == 0.0
    assert kw["num_inference_steps"] == 4
    # Prompt kwargs follow the caps: compel=False bases (krea2/openmoss) get raw
    # strings; zimage's CompelForZImage route (diffusers-ui-xt4, builder stubbed
    # by _stub_compel_encoder) hands the pipeline its list-form embeds with the
    # strings suppressed.
    if caps.compel:
        assert kw["prompt"] is None and kw["negative_prompt"] is None
        assert isinstance(kw["prompt_embeds"], list)
        assert len(kw["prompt_embeds"]) == len(kw["negative_prompt_embeds"]) == 1
    else:
        assert isinstance(kw["prompt"], str)
        assert "prompt_embeds" not in kw
    # guidance_rescale absent (cfg_rescale=False)
    assert "guidance_rescale" not in kw
    # callback_on_step_end present iff step_callback
    assert ("callback_on_step_end" in kw) is caps.step_callback
    if caps.preview_variant is None:
        # preview_variant None => the (hrp.2-guarded) decode path is dead code
        assert preview_calls == []
    else:
        assert preview_calls, "base declares a preview variant but decoded nothing"
        assert all(c["variant"] == caps.preview_variant for c in preview_calls)
        assert all(c.get("pipeline") is pipe for c in preview_calls)
    # the scheduler.step wrap (cancel and/or x̂₀ stash) must never leak
    assert pipe.scheduler.step.__func__ is ContractScheduler.step
    # scheduler_swap=False => serialized scheduler untouched
    worker._queue.mark_completed.assert_awaited_once()


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_reference_edit_call_contract(tmp_path, monkeypatch, spec):
    """The "reference_edit" img2img mode (diffusers-ui-2xi.2): ONE un-squashed
    PIL for the whole batch and NEVER a strength= kwarg — the real
    Flux2KleinPipeline __call__ rejects both of those mistakes."""
    if spec.img2img_impl != "reference_edit":
        pytest.skip(f"{spec.id} does not use the reference_edit mode")
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (800, 600), "red").save(settings.images_dir / "ref.png")

    items = [_item(init_image="ref.png", strength=0.3, width=512, height=512)
             for _ in range(2)]
    for it in items:
        it.status = ItemStatus.PROCESSING
    oom = await worker._run_batch(items)
    assert oom is False

    kw = pipe.last_kwargs
    assert "strength" not in kw, "reference_edit must not pass strength"
    # Klein reads a LIST as multiple references for ONE generation — a batch
    # of N items must therefore still carry a single PIL.
    assert isinstance(kw["image"], PILImage.Image)
    assert kw["image"].size == (800, 600), "reference must not be squashed to the output dims"
    worker._queue.mark_completed.assert_awaited()

    # ── multi-reference (diffusers-ui-2xi.5): primary + extras → ONE shared
    # ordered list (never multiplied by batch size), extras un-squashed too.
    pipe2 = ContractPipeline(spec)
    worker._loader.load.return_value = pipe2
    PILImage.new("RGB", (300, 700), "green").save(settings.images_dir / "ref2.png")
    items = [_item(init_image="ref.png", reference_images=["ref2.png"],
                   width=512, height=512) for _ in range(2)]
    for it in items:
        it.status = ItemStatus.PROCESSING
    oom = await worker._run_batch(items)
    assert oom is False
    imgs = pipe2.last_kwargs["image"]
    assert isinstance(imgs, list) and len(imgs) == 2      # 2 references, not batch×
    assert [im.size for im in imgs] == [(800, 600), (300, 700)]  # order preserved


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_typed_negative_omitted_and_recorded_away(tmp_path, monkeypatch, spec):
    """caps.negative_prompt=False (FLUX.2 Klein, diffusers-ui-2xi.3): the kwarg
    is omitted from the call (the real __call__ would TypeError), and a typed
    negative is RECORDED as "" — gallery metadata describes the render, whose
    uncond branch is always the encoded empty string (null_conditioning rule).
    Other bases must still receive the string (generation-contract above)."""
    if spec.capabilities.negative_prompt:
        pytest.skip(f"{spec.id} accepts negative_prompt")
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)

    item = _item(negative_prompt="ugly, blurry", cfg=4.0)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False
    assert "negative_prompt" not in pipe.last_kwargs
    assert "negative_prompt_embeds" not in pipe.last_kwargs
    assert item.params.negative_prompt == ""


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_scheduler_never_swapped(tmp_path, monkeypatch, spec):
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)
    sched_id = id(pipe.scheduler)
    item = _item(sampler="dpmpp_2m")
    item.status = ItemStatus.PROCESSING
    await worker._run_batch([item])
    assert id(pipe.scheduler) == sched_id


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_unsupported_features_fail_fast_before_load(tmp_path, monkeypatch, spec):
    """img2img is unsupported on the modern bases that say so (flux2_klein is
    the first exception — reference_edit, covered by its own contract below);
    LoRA fail-fast stays in the contract for rows whose capabilities say
    loras=False (none today — LoRAs were enabled by diffusers-ui-pg6)."""
    worker = _bare_worker(tmp_path, monkeypatch, spec)
    cases = []
    if not spec.capabilities.img2img:
        cases.append(({"init_image": "src.png"}, "img2img"))
    if spec.img2img_impl != "reference_edit":
        # multi-reference is reference_edit-only (diffusers-ui-2xi.5)
        cases.append(({"reference_images": ["extra.png"]}, "reference"))
    if not spec.capabilities.loras:
        cases.append(({"lora_keys": ["a.safetensors"]}, "LoRA"))
    for kwargs, needle in cases:
        item = _item(**kwargs)
        oom = await worker._run_batch([item])
        assert oom is False
        worker._loader.load.assert_not_called()
        error = worker._queue.mark_failed.await_args.args[1]
        assert needle in error and spec.id in error
        worker._queue.mark_failed.reset_mock()
        worker._loader.load.reset_mock()


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_lora_load_route_contract(tmp_path, monkeypatch, spec):
    """loras-capable modern bases generate with adapters injected via exactly
    the route their BaseSpec declares (diffusers-ui-pg6)."""
    if not spec.capabilities.loras:
        pytest.skip(f"{spec.id} declares loras=False")
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)

    item = _item(lora_keys=["style.safetensors"], lora_strengths=[0.8])
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False
    worker._queue.mark_completed.assert_awaited_once()

    tags = [t for t, _, _ in pipe.lora_calls]
    route = f"{spec.lora_target}."
    assert tags and all(t.startswith(route) for t in tags)
    assert any(t.endswith("load_lora_weights") if route == "pipeline."
               else t.endswith("load_lora_adapter") for t in tags)
    set_call = next((a, k) for t, a, k in pipe.lora_calls if t.endswith("set_adapters"))
    _, kwargs = set_call
    weight_kw = "adapter_weights" if route == "pipeline." else "weights"
    assert kwargs[weight_kw] == [0.8]
    # second batch, same set -> weights refreshed without re-load
    item2 = _item(lora_keys=["style.safetensors"], lora_strengths=[0.3])
    item2.status = ItemStatus.PROCESSING
    await worker._run_batch([item2])
    load_tag = ("pipeline.load_lora_weights" if route == "pipeline."
                else "transformer.load_lora_adapter")
    assert [t for t, _, _ in pipe.lora_calls].count(load_tag) == 1


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_inflight_cancel_marks_item_cancelled(tmp_path, monkeypatch, spec):
    """Cancellation stays active per-step on BOTH hook styles: the
    callback_on_step_end check (step_callback=True) and the temporary
    scheduler.step wrapper (step_callback=False)."""
    pipe = ContractPipeline(spec)
    worker = _bare_worker(tmp_path, monkeypatch, spec, pipe)

    def poke(i: int):
        if i >= 2:
            worker._cancel_event.set()

    pipe.mid_run = poke
    original_step = pipe.scheduler.step

    item = _item(steps=8)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False

    worker._queue.mark_cancelled.assert_awaited_once()
    events = [c.args[0] for c in worker._broadcaster.broadcast_event.await_args_list]
    assert "queue_item_cancelled" in events
    # the scheduler.step wrapper must never leak
    assert pipe.scheduler.step.__func__ is original_step.__func__


# ── loader quantization contract (mocked from_pretrained, no GPU) ─────────

@pytest.fixture
def capture_pretrained(monkeypatch):
    calls: dict = {"count": 0, "kwargs": None, "pipeline": None}

    def fake_from_pretrained(source, **kwargs):
        calls["count"] += 1
        calls["kwargs"] = kwargs
        calls["pipeline"] = SimpleNamespace(
            scheduler=ContractScheduler(),
            vae=SimpleNamespace(enable_tiling=MagicMock()),
            to=MagicMock(return_value=None),
        )
        return calls["pipeline"]

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    return calls


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
def test_int4_quantized_load_contract_on_cuda(spec, capture_pretrained, monkeypatch):
    from diffusers.quantizers import PipelineQuantizationConfig

    monkeypatch.setattr(settings, "device", "cuda")
    entry = ModelEntry(key=f"{spec.id}-q", name="Q", base=spec.id,
                       source="org/repo", source_type="hf_repo_id",
                       quantization="int4")
    PipelineLoader().load(entry)

    kw = capture_pretrained["kwargs"]
    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.quant_backend == "bitsandbytes_4bit"
    assert pqc.quant_kwargs == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.bfloat16,
    }
    assert pqc.components_to_quantize == list(spec.quantizable_components)
    assert "vae" not in pqc.components_to_quantize
    assert kw["device_map"] == "balanced"
    # bnb weights cannot be .to()-moved after load
    capture_pretrained["pipeline"].to.assert_not_called()


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
def test_int8_quantized_load_contract_on_cuda(spec, capture_pretrained, monkeypatch):
    """diffusers-ui-mxv.1: int8 = TorchAO int8wo via a granular per-library
    quant_mapping, no device_map, placement via post-load pipeline.to()."""
    import diffusers
    import transformers.utils.quantization_config
    from diffusers.quantizers import PipelineQuantizationConfig
    from torchao.quantization import Int8WeightOnlyConfig

    monkeypatch.setattr(settings, "device", "cuda")
    # pin the mxv.1 high-RAM path (jnh low-RAM mode has its own contract test)
    monkeypatch.setattr(settings, "low_ram_int8_load", "off")
    entry = ModelEntry(key=f"{spec.id}-q", name="Q", base=spec.id,
                       source="org/repo", source_type="hf_repo_id",
                       quantization="int8")
    PipelineLoader().load(entry)

    kw = capture_pretrained["kwargs"]
    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.is_granular
    assert set(pqc.quant_mapping) == set(spec.quantizable_components)
    assert "vae" not in pqc.quant_mapping
    assert isinstance(pqc.quant_mapping["transformer"], diffusers.TorchAoConfig)
    assert isinstance(pqc.quant_mapping["text_encoder"],
                      transformers.utils.quantization_config.TorchAoConfig)
    for cfg in pqc.quant_mapping.values():
        assert isinstance(cfg.quant_type, Int8WeightOnlyConfig)
    # TorchAO Int8Tensors are .to()-movable: placed post-load, not via
    # device_map (which would size components in unquantized bf16)
    assert "device_map" not in kw
    capture_pretrained["pipeline"].to.assert_called_once_with(
        device=settings.device)


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
def test_int8_low_ram_contract_on_cuda(spec, capture_pretrained, monkeypatch):
    """diffusers-ui-jnh: low-host-RAM int8 adds the explicit device-type map
    "cuda" to the same granular torchao recipe — bypassing the "balanced"
    bf16-sizing planner so weights materialize per-shard on the GPU. The
    post-load .to() stays (legal for device-type maps, no-op when settings
    matches) and the quant_mapping identity requirements are untouched."""
    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr(settings, "low_ram_int8_load", "on")
    entry = ModelEntry(key=f"{spec.id}-q", name="Q", base=spec.id,
                       source="org/repo", source_type="hf_repo_id",
                       quantization="int8")
    PipelineLoader().load(entry)

    kw = capture_pretrained["kwargs"]
    assert kw["device_map"] == "cuda"  # never "balanced": that sizes in bf16
    assert kw["quantization_config"].is_granular
    assert set(kw["quantization_config"].quant_mapping) == set(
        spec.quantizable_components)
    capture_pretrained["pipeline"].to.assert_called_once_with(
        device=settings.device)


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
def test_quantized_load_requires_cuda(spec, capture_pretrained, monkeypatch):
    monkeypatch.setattr(settings, "device", "mps")
    entry = ModelEntry(key=f"{spec.id}-q", name="Q", base=spec.id,
                       source="org/repo", source_type="hf_repo_id",
                       quantization="int8")
    with pytest.raises(PipelineLoadError, match="requires a CUDA device"):
        PipelineLoader().load(entry)
    assert capture_pretrained["count"] == 0


# ── API contract (per modern base) ────────────────────────────────────────

async def _wait_status(client, item_id: int, wanted: tuple[str, ...],
                       timeout: float = 10.0) -> str:
    deadline = time.perf_counter() + timeout
    status = "?"
    while time.perf_counter() < deadline:
        resp = await client.get(f"/api/v1/queue/default/i/{item_id}")
        status = resp.json()["status"]
        if status in wanted:
            return status
        await asyncio.sleep(0.02)
    return status


@pytest.fixture
async def modern_client(client, monkeypatch):
    """API client whose loader serves one spec-driven ContractPipeline per
    base and whose worker task actually runs (httpx ASGITransport skips the
    app lifespan)."""
    pipelines: dict[str, ContractPipeline] = {}

    def fake_load(self, entry, vae_slicing=False):
        pipe = pipelines.get(entry.base)
        if pipe is None:
            pipe = pipelines[entry.base] = ContractPipeline(spec_for(entry.base))
        return pipe

    monkeypatch.setattr(PipelineLoader, "load", fake_load)
    # zimage's caps.compel sends the live worker through CompelForZImage —
    # same stub as _bare_worker; compel=False specs are no-ops here.
    for spec in MODERN_SPECS:
        _stub_compel_encoder(monkeypatch, spec)
    worker = client._transport.app.state.worker
    task = asyncio.create_task(worker.run())
    try:
        yield client, pipelines
    finally:
        await worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_bases_endpoint_lists_modern_base(client, spec):
    resp = await client.get("/api/v2/models/bases")
    assert resp.status_code == 200
    rows = {b["id"]: b for b in resp.json()["bases"]}
    assert spec.id in rows
    assert rows[spec.id]["capabilities"] == spec_to_public_dict(spec)["capabilities"]


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_install_roundtrip_both_source_types(client, spec, tmp_path):
    hf = await client.post(
        "/api/v2/models/install?source=org/modern-hf",
        json={"name": f"{spec.id} HF", "base": spec.id, "source_type": "hf_repo_id"},
    )
    local_dir = tmp_path / f"{spec.id}-local"
    local_dir.mkdir()
    lp = await client.post(
        f"/api/v2/models/install?source={local_dir}",
        json={"name": f"{spec.id} local", "base": spec.id, "source_type": "local_path"},
    )
    assert hf.status_code == lp.status_code == 200
    listing = (await client.get("/api/v2/models/")).json()["models"]
    keys = {m["key"] for m in listing}
    assert {hf.json()["key"], lp.json()["key"]} <= keys


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_scan_detects_pipeline_without_sana_misdetection(client, spec, tmp_path):
    """model_index.json carrying a "transformer" component must detect as the
    spec's base (never the sana heuristic), via the spec's strongest signal."""
    pipeline_dir = tmp_path / f"{spec.id}-ckpt"
    pipeline_dir.mkdir()
    index = {"_class_name": (spec.class_names[0] if spec.class_names
                             else f"Unrelated{spec.id}"),
             "transformer": ["custom", "Transformer2DModel"],
             "vae": ["diffusers", "AutoencoderKL"],
             "text_encoder": ["transformers", "TextModel"]}
    (pipeline_dir / "model_index.json").write_text(json.dumps(index))
    for fname in spec.file_signatures:
        (pipeline_dir / fname).write_text("# shipped remote code\n")
    if not spec.class_names and not spec.file_signatures:
        # name-pattern fallback only: fold the first pattern into the dir name
        renamed = tmp_path / f"{spec.name_patterns[0]}-model"
        pipeline_dir.rename(renamed)

    resp = await client.get(
        "/api/v2/models/scan_local_dir", params={"path": str(tmp_path)})
    assert resp.status_code == 200
    candidates = [c for c in resp.json()["candidates"] if c["kind"] == "model"]
    assert any(c["base"] == spec.id for c in candidates), \
        f"{spec.id} not detected among {[(c['name'], c['base']) for c in candidates]}"


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
@pytest.mark.parametrize("quant", ["int8", "int4"])
async def test_quantization_registration_accepted(client, spec, quant):
    resp = await client.post(
        "/api/v2/models/install?source=org/q",
        json={"name": "Q", "base": spec.id, "source_type": "hf_repo_id",
              "quantization": quant},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["quantization"] == quant
    other = "int4" if quant == "int8" else "int8"
    patched = await client.patch(f"/api/v2/models/{resp.json()['key']}",
                                 json={"quantization": other})
    assert patched.status_code == 200
    assert patched.json()["quantization"] == other


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_bogus_quantization_rejected(client, spec):
    resp = await client.post(
        "/api/v2/models/install?source=org/bad",
        json={"name": "B", "base": spec.id, "source_type": "hf_repo_id",
              "quantization": "fp8"},
    )
    assert resp.status_code == 400


@pytest.mark.parametrize("spec", MODERN_SPECS, ids=MODERN_IDS)
async def test_generate_cancel_resubmit_flow(modern_client, spec):
    client, pipelines = modern_client
    key = (await client.post(
        "/api/v2/models/install?source=org/flow",
        json={"name": f"{spec.id} F", "base": spec.id, "source_type": "hf_repo_id"},
    )).json()["key"]

    # in-flight cancel: sleep mid-run so the PUT lands during generation.
    # Pre-create the pipeline (fake_load reuses it) so the hook is armed
    # before the run starts.
    pipe = pipelines.setdefault(spec.id, ContractPipeline(spec))

    def slow(i: int):
        if i == 0:
            time.sleep(0.4)

    pipe.mid_run = slow
    item_id = (await client.post(
        "/api/v1/queue/default/enqueue_batch",
        json={"batch": {"prompt": "a cat", "negative_prompt": "", "seed": 7,
                        "width": 500, "height": 600, "steps": 4, "cfg": 0.0,
                        "cfg_rescale_multiplier": 0.0, "sampler": "euler",
                        "model_key": key, "board_id": "test_board", "count": 1}},
    )).json()["items"][0]["item_id"]
    assert await _wait_status(client, item_id, ("processing",)) == "processing"
    resp = await client.put("/api/v1/queue/default/cancel_current")
    assert resp.status_code == 200
    assert await _wait_status(client, item_id, ("cancelled",)) == "cancelled"
    pipe.mid_run = None

    # resubmit preserves cfg == 0.0 and the model key
    new_id = (await client.post(
        f"/api/v1/queue/default/i/{item_id}/resubmit")).json()["item_id"]
    assert await _wait_status(client, new_id, ("completed",)) == "completed"
    items = (await client.get("/api/v1/queue/default/")).json()["items"]
    row = next(i for i in items if i["item_id"] == new_id)
    assert row["cfg"] == 0.0
    assert row["model_key"] == key
    # and the pipeline actually saw snapped 16-multiples (shared for moderns)
    assert pipe.last_kwargs["width"] % spec.capabilities.resolution_step == 0
    # gallery metadata must record the actual rendered dimensions (496x608),
    # not the un-snapped request params (500x600)
    meta = (await client.get(f"/api/v1/images/i/{row['image_name']}/metadata")).json()
    assert (meta["width"], meta["height"]) == (496, 608)
