"""Single declarative registry of model bases (``BaseSpec``).

One entry per base owns everything that used to be duplicated across the
codebase:

- worker capabilities (re-exported through ``backend/pipeline/capabilities.py``)
- scanner detection rules (``class_names`` / ``file_signatures`` / ``name_patterns``)
- UI metadata for the frontend (labels, install hints, sampling defaults),
  served as JSON by ``GET /api/v2/models/bases``
- loader configuration (``loader_kind``, ``dtype``, quantization/remote-code
  knobs) consumed by the generic modern loader in ``loader.py``

Adding a new modern diffusers base should then mean adding ONE entry here
(plus a test fixture) — no other production file changes.

Ordering matters: ``BASE_SPECS`` is deliberately ordered **newest /
most-specific first** so the scanner and frontend name-pattern fallbacks check
specific bases before generic ones (a hypothetical ``sdxl-2`` must not be
swallowed by the ``sd-2`` or ``sdxl`` patterns, custom transformer pipelines
not by the sana ``"transformer"`` heuristic).

No ``torch`` import at module load: dtypes are plain strings so this module
stays fast and pure-Python for unit tests and API serialization;
``loader._resolve_dtype()`` maps them to torch dtypes at load time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BaseCapabilities:
    resolution_step: int             # dims must snap to a multiple of this
    preview_variant: str | None      # live-preview decoder key: a TAESD variant
                                     # ("sd1"/"sdxl"/"sana"), a TAE-family tiny
                                     # decoder for a 16/32-ch flow-match space
                                     # ("taef1"→FLUX.1-shape, "taef2"→FLUX.2,
                                     # "taew21"→Wan 2.1 — diffusers-ui-j2a),
                                     # "vae" (decode the scheduler's x̂₀ with
                                     # the pipeline's own VAE — generic
                                     # fallback for spaces with no TAE),
                                     # or None => no live preview frames
    scheduler_swap: bool             # may _apply_scheduler replace the serialized scheduler?
                                     # (False => prediction_type is ignored too)
    step_callback: bool              # does the pipeline accept callback_on_step_end?
                                     # (the cancel + preview path)
    compel: bool                     # is prompt encoding via Compel supported at all?
    cfg_rescale: bool                # does __call__ accept `guidance_rescale`?
    fp16_autocast: bool              # wrap CUDA runs in a float16 autocast? (False for bf16-native bases)
    img2img: bool
    loras: bool
    merges: bool
    quantization: bool               # does the loader honor int8/int4?
    # Does this base have a *trained* CFG null the user can pick at inference
    # time instead of the encoding of ""? True only for SANA (diffusers-ui-gs7):
    # its training-time CFG-drop swaps the caption for the transformer's
    # ``y_embedding`` buffer, which the loader can recover from a sidecar
    # (``settings.sana_null_embeds_dir``). Bases without such a buffer always
    # condition the uncond branch on the negative prompt as typed (empty string
    # when blank). Defaulted so the table stays append-only for new bases.
    trained_null: bool = False
    # Can the worker run Normalized Attention Guidance on this base
    # (diffusers-ui-cx3)? NAG restores negative prompting on CFG-free runs by
    # extrapolating inside the transformer's attention features, so it needs a
    # per-base attention hook — implemented for the Z-Image single-stream
    # blocks in ``backend/pipeline/nag.py``. The worker only activates it when
    # the row is True AND the run is CFG-free with a non-blank negative and
    # nag_scale > 1.0. Defaulted so the table stays append-only.
    nag: bool = False
    # Does the pipeline's __call__ accept a ``negative_prompt`` STRING kwarg?
    # All bases yes, except Flux2KleinPipeline (diffusers-ui-2xi.3), whose
    # signature has only ``prompt``/``prompt_embeds``/``negative_prompt_embeds``
    # — its uncond branch is hardcoded to ``""``. The worker therefore omits
    # the kwarg on the raw-string path and rewrites typed negatives to "" in
    # the item metadata (gallery values must describe the render, the
    # null_conditioning rule); the UI hides the negative box (served as
    # ``capabilities.negativePrompt``). Defaulted True so the table stays
    # append-only.
    negative_prompt: bool = True
    # Media modality & video frame constraints (diffusers-ui-dok.1).
    # Video bases declare media_type="video" plus the legal frame cadence
    # (num_frames = frame_step * k + frame_offset, e.g. 4k + 1 for Wan) and
    # default_frames / default_fps.
    media_type: Literal["image", "video"] = "image"
    frame_step: int = 4
    frame_offset: int = 1
    default_frames: int | None = None
    default_fps: int | None = None


@dataclass(frozen=True)
class PrequantAffine:
    """Loader recipe for repos that arrive already int8-quantized in the
    **MLX-affine** format (``mzbac/*-8bit`` and friends).

    Such a repo is not a valid diffusers snapshot: the transformer subfolder
    ships ``model-0000N-of-0000M.safetensors`` with no
    ``diffusion_pytorch_model.safetensors[.index.json]``, and every quantized
    Linear is a U32-packed ``.weight`` + ``.scales`` + ``.biases`` triple
    (``backend/model_registry/mlx_affine.py``). ``from_pretrained`` therefore
    cannot read it at all and the components have to be assembled by hand.

    Two things cannot come from the repo itself and are declared here:

    ``pipeline_class``
        The repo's ``model_index.json`` is unreliable in exactly these
        community repos (mzbac's declares ``QwenImagePipeline`` while
        ``transformer/config.json`` says ``ZImageTransformer2DModel``), so the
        class to construct is taken from the base, not the snapshot.

    ``te_fallback``
        The text encoder is MLX-quantized the same way, but ``transformers`` has
        no affine ingest hook, so it is loaded dense from the canonical repo of
        the same architecture. The transformer is the big win (7.7 GB vs 33 GB);
        re-fetching Qwen3-4B is the cheaper half of the old download.
    """
    pipeline_class: str
    te_fallback: str


@dataclass(frozen=True)
class VariantDefault:
    """Sampling default applied when the model NAME contains ``substring``
    (checked against model.name.lower()), e.g. turbo variants.

    ``cfg_locked`` marks a *distilled* variant: its guidance was baked into
    the weights during distillation, so ``cfg`` is not merely the initial
    value — it is the only legal one (CFG above it re-adds the uncond branch
    the distillation removed). ``cfg_constraint_for`` / ``cfg_conflict_error``
    read this, ``enqueue_batch`` enforces it, and the UI locks the input.
    """
    substring: str
    steps: int
    cfg: float
    cfg_locked: bool = False


# ---------------------------------------------------------------------------
# Sampler families (names only)
#
# Which samplers a base can denoise with is decided by what the base's model is
# trained to predict — NOT by whether the worker may swap the scheduler:
#
#   "epsilon" — noise / velocity prediction (SD 1.x, SD 2.x, SDXL): the DPMSolver,
#               Euler, DDIM, LMS and KDPM2 samplers.
#   "flow"    — linear-flow (rectified-flow) prediction (SANA, krea2, openmoss,
#               zimage): only the euler flow-match family.
#
# The names live HERE (not in ``worker.SAMPLER_MAP``) because this module must
# stay torch-free and because the API, the worker and the frontend all need the
# same policy; ``worker.SAMPLER_MAP`` owns the name → scheduler-class mapping and
# tests/unit/test_bases.py asserts the two lists never drift.
#
# Getting this wrong is not loud: ``_apply_scheduler`` builds the new scheduler
# from the *serialized* config, which for a flow base carries
# ``prediction_type="flow_prediction"``, and diffusers copies that field into
# whatever class is asked for. ``EulerAncestralDiscreteScheduler`` accepts it at
# construction and only then refuses it inside its first ``step()`` —
# "prediction_type given as flow_prediction must be one of `epsilon`, or
# `v_prediction`" — i.e. minutes into a run, after the VRAM was spent.
# ---------------------------------------------------------------------------
EPSILON_SAMPLERS: tuple[str, ...] = (
    # index 0 is the default for every SD-family base (see ``samplers_for_base``)
    "dpmpp_2m", "dpmpp", "dpmpp_sde", "dpmpp_sde_k", "dpmpp_2m_sde",
    "dpmpp_2m_sde_k", "dpmpp_3m", "euler", "euler_a", "ddim", "lms", "kdpm_2_a",
)
FLOW_MATCH_SAMPLERS: tuple[str, ...] = (
    # index 0 is the default for every flow base (see ``samplers_for_base``)
    "euler_flowmatch_dynshift", "euler_flowmatch_shift1", "euler_flowmatch_shift8",
)

_SAMPLER_FAMILIES: dict[str, tuple[str, ...]] = {
    "epsilon": EPSILON_SAMPLERS,
    "flow": FLOW_MATCH_SAMPLERS,
}

@dataclass(frozen=True)
class BaseSpec:
    # ── identity & UI ─────────────────────────────────────────────────
    id: str
    label: str                                   # HF-install dropdown label
    badge_label: str                             # short chip label on model cards
    capabilities: BaseCapabilities
    install_hint: str | None = None              # license / remote-code notice in the install card

    # ── scanner detection rules (specificity: file > class > name) ────
    class_names: tuple[str, ...] = ()            # model_index.json["_class_name"] matches
    file_signatures: tuple[str, ...] = ()        # file that must exist in the pipeline dir
    name_patterns: tuple[str, ...] = ()          # lowercased-substring fallback

    # ── sampling defaults (applied on model switch; None = keep user values) ──
    default_steps: int | None = None
    default_cfg: float | None = None
    variant_defaults: tuple[VariantDefault, ...] = ()
    # Which sampler family this base's model can run — see ``EPSILON_SAMPLERS``.
    # Drives the Generate-panel sampler list, the ``enqueue_batch`` default and
    # its family-mismatch rejection, and the worker's pre-swap guard.
    sampler_family: Literal["epsilon", "flow"] = "epsilon"
    # How this base runs img2img — the ONE place the mode is decided (read by
    # ``capabilities.img2img_impl_for``, and served to the UI so it can hide
    # controls the mode ignores):
    #   "native"                — pass ``image`` + ``strength`` to __call__ (SD family).
    #   "precomputed_timesteps" — truncate the schedule + patch the scheduler
    #                             (SANA's __call__ cannot take a pre-noised latent).
    #   "reference_edit"        — pass ``image`` ONLY (diffusers-ui-2xi.2): FLUX.2
    #                             Klein's __call__ has no ``strength`` at all — the
    #                             image is a conditioning reference, and the worker
    #                             must not squash-resize it either.
    # None = img2img unsupported; must agree with ``capabilities.img2img``
    # (a test asserts the two never disagree).
    img2img_impl: Literal["native", "precomputed_timesteps", "reference_edit", "first_frame"] | None = None

    # ── loader configuration (consumed by loader._load_modern_pipeline /
    #    PipelineLoader.load dispatch) ────────────────────────────────
    loader_kind: Literal["legacy_sd", "sana", "modern"] = "legacy_sd"
    dtype: str | dict[str, str] = "bfloat16"     # str, or per-module dict with a "default" key
    quantizable_components: tuple[str, ...] = () # e.g. ("transformer", "text_encoder"); VAE never listed
    custom_pipeline: str | None = None           # remote-code pipeline module, e.g. "pipeline_moss_image"
    lora_target: Literal["pipeline", "transformer"] = "pipeline"
    # Where the worker injects LoRAs (diffusers-ui-pg6): "pipeline" = the native
    # LoraPipeline mixin (pipeline.load_lora_weights — includes the community
    # format converters for krea2/zimage); "transformer" = remote-code pipelines
    # without a pipeline-level LoRA API (openmoss) get PEFT adapters injected
    # directly on the ModelMixin transformer (transformer.load_lora_adapter).
    reinit_scheduler: bool = False               # rebuild scheduler from its config after load
    default_vae_tiling: bool = False             # best-effort VAE tiling even when entry.vae_tiling is False
    load_error_hint: str | None = None           # extra guidance appended to load failures
    # Set when this base has a pre-quantized MLX-affine repo family the modern
    # loader must route around ``from_pretrained`` for (diffusers-ui-r5y). None
    # means no probe at load time at all — no extra network round trip.
    prequant_affine: PrequantAffine | None = None
    # Memory offload strategy for large pipelines on 16 GB GPUs (diffusers-ui-dok.4):
    #   "none"       — place the whole pipeline on settings.device at load time.
    #   "staged_cpu" — keep components offloaded to CPU at load time and stage
    #                  text_encoder / transformer / vae onto GPU sequentially.
    offload_strategy: Literal["none", "staged_cpu"] = "none"
    # Optional allow-list of quantization modes honored by this base's loader
    # (e.g. ("int8", "fp8_int8") for Wan where bitsandbytes int4 is disallowed).
    # None means the legacy default ("int8", "int4") when capabilities.quantization is True.
    allowed_quantizations: tuple[str, ...] | None = None


# Ordered newest / most-specific first — see module docstring.
BASE_SPECS: dict[str, BaseSpec] = {
    # wan22_5b — Wan 2.2 5B TI2V (diffusers-ui-dok.4). Ordered before wan21 so
    # specific Wan 2.2 patterns match first. 48-ch AutoencoderKLWan (fp32,
    # tiled by default) is incompatible with taew21 (preview_variant=None).
    "wan22_5b": BaseSpec(
        id="wan22_5b",
        label="Wan 2.2 5B (TI2V)",
        badge_label="Wan 2.2 5B",
        capabilities=BaseCapabilities(
            resolution_step=32, preview_variant=None, scheduler_swap=False,
            step_callback=True, compel=False, cfg_rescale=False,
            fp16_autocast=False, img2img=True, loras=True, merges=False,
            quantization=True, negative_prompt=True,
            media_type="video", frame_step=4, frame_offset=1,
            default_frames=49, default_fps=24,
        ),
        class_names=("WanPipeline", "WanImageToVideoPipeline"),
        name_patterns=("wan2.2-ti2v-5b", "wan22-5b", "wan2.2-5b"),
        default_steps=40,
        default_cfg=5.0,
        sampler_family="flow",
        img2img_impl="first_frame",
        loader_kind="modern",
        dtype={"default": "bfloat16", "vae": "float32"},
        quantizable_components=("transformer", "text_encoder"),
        default_vae_tiling=True,
        offload_strategy="staged_cpu",
        allowed_quantizations=("int8", "fp8_int8"),
    ),
    # wan21 — Wan 2.1 video checkpoints (diffusers-ui-dok.4). 16-ch Wan VAE
    # supports taew21 tiny previews and 16px spatial alignment; 16 fps default.
    "wan21": BaseSpec(
        id="wan21",
        label="Wan 2.1",
        badge_label="Wan 2.1",
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant="taew21", scheduler_swap=False,
            step_callback=True, compel=False, cfg_rescale=False,
            fp16_autocast=False, img2img=True, loras=True, merges=False,
            quantization=True, negative_prompt=True,
            media_type="video", frame_step=4, frame_offset=1,
            default_frames=49, default_fps=16,
        ),
        name_patterns=("wan2.1", "wan21"),
        default_steps=40,
        default_cfg=5.0,
        sampler_family="flow",
        img2img_impl="first_frame",
        loader_kind="modern",
        dtype={"default": "bfloat16", "vae": "float32"},
        quantizable_components=("transformer", "text_encoder"),
        default_vae_tiling=True,
        offload_strategy="staged_cpu",
        allowed_quantizations=("int8", "fp8_int8"),
    ),
    # flux2_klein — FLUX.2 [klein] (diffusers-ui-2xi.1). ``Flux2KleinPipeline``
    # ships native in diffusers 0.43, so this is another pure-declaration row
    # like zimage: bf16 DiT + Qwen3 text encoder, the FLUX.2 VAE (f8, 32-ch,
    # 2×2-patchified to 128-ch tokens on an f16 grid — i.e. the ``multiple_of``
    # 16 the pipeline floors image dims to) whose latent space madebyollin's
    # taef2 tiny decoder was trained on, and the stock tuned flow-match
    # scheduler.
    # img2img is the "reference_edit" mode (diffusers-ui-2xi.2): the pipeline
    # takes ``image=`` but NO ``strength``, so the worker passes the un-squashed
    # reference straight through and the UI hides the inert Strength slider.
    "flux2_klein": BaseSpec(
        id="flux2_klein",
        label="FLUX.2 Klein",
        badge_label="FLUX.2 Klein",
        # Apache 2.0, ungated (the klein releases are the open FLUX.2 line) —
        # no install hint needed.
        capabilities=BaseCapabilities(
            # resolution_step=16 matches the VAE grid the pipeline floors to
            # (it further floors its own latent grid to vae_scale_factor*2=32,
            # which the packed-token math handles internally).
            # preview_variant="taef2": the FLUX.2 32-ch latent space, same
            # tiny decoder openmoss uses — but Klein's sampling latents are
            # 3-D packed token sequences (B, S, 128), unpacked by
            # preview.py (diffusers-ui-2xi.4).
            resolution_step=16, preview_variant="taef2", scheduler_swap=False, step_callback=True,
            # compel=False: the Qwen3 encoder concatenates hidden layers
            # (9, 18, 27) into 7680-d rows — a different recipe from Z-Image's
            # penultimate layer, so there is no CompelForFlux2Klein yet
            # (diffusers-ui-2xi.7). cfg_rescale: __call__ has no such kwarg.
            # negative_prompt=False: __call__ has no negative_prompt kwarg —
            # the uncond branch is always the encoded "" (diffusers-ui-2xi.3).
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=True, loras=True,
            merges=False, quantization=True, negative_prompt=False,
        ),
        class_names=("Flux2KleinPipeline",),
        # "klein" is the specific token of every official and community FLUX.2
        # [klein] repo; plain FLUX repos ("flux-2-dev", "flux1-dev") must not
        # match, so no bare "flux" patterns.
        name_patterns=("klein",),
        default_steps=50,
        default_cfg=4.0,
        # Official model cards (checked Dec 2026, black-forest-labs): the
        # distilled students (FLUX.2-klein-4b / -9b) run 4 steps at guidance
        # 1.0 — guidance baked in, so those rows LOCK cfg to 1.0 (the same
        # cfg_locked machinery as the turbo rows, diffusers-ui-zqz; the label
        # generalization is diffusers-ui-2xi.6). The "*-base-*" checkpoints are
        # the non-distilled teachers' line: 50 steps at CFG 4.0, unlocked.
        # First match wins, so "base" must precede the size tokens.
        variant_defaults=(
            VariantDefault("base", 50, 4.0),
            VariantDefault("4b", 4, 1.0, cfg_locked=True),
            VariantDefault("9b", 4, 1.0, cfg_locked=True),
        ),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=("transformer", "text_encoder"),
        sampler_family="flow",
        img2img_impl="reference_edit",
    ),
    # krea2 — loads through the generic modern loader (diffusers-ui-hrp.2):
    # int8/int4 quantization of transformer + text_encoder is supported on day
    # one, so the capability row matches openmoss's (Gated license access aside).
    "krea2": BaseSpec(
        id="krea2",
        label="Krea 2",
        badge_label="Krea 2",
        install_hint=(
            "Krea 2 repos are gated by the Krea Community License: accept it on "
            "the model page and paste an HF token."
        ),
        capabilities=BaseCapabilities(
            # preview_variant="taew21" (diffusers-ui-j2a): Krea 2 ships the
            # Qwen-Image VAE = the Wan 2.1 video VAE (f8, 16-ch), and madebyollin
            # trains taew2_1 against exactly that diffusion-latent space (InvokeAI
            # and mlx-taef map Krea-2 → TAEW2.1). Latents are packed token
            # sequences during sampling; preview.py unpacks them and caps frames
            # at 512px long edge (heavier tiny decoder). Full-VAE fallback.
            resolution_step=16, preview_variant="taew21", scheduler_swap=False, step_callback=True,
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True,
        ),
        class_names=("Krea2Pipeline",),
        name_patterns=("krea",),
        default_steps=28,
        default_cfg=4.5,
        variant_defaults=(VariantDefault("turbo", 8, 0.0, cfg_locked=True),),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=("transformer", "text_encoder"),
        sampler_family="flow",
        load_error_hint=(
            "Krea 2 repos are gated by the Krea Community License: accept it on "
            "the model page and paste an HF token (hf_api_key)."
        ),
    ),
    "openmoss": BaseSpec(
        id="openmoss",
        label="MOSS-Image (OpenMOSS)",
        badge_label="MOSS-Image",
        install_hint=(
            "MOSS-Image ships custom Python that this app executes locally; only "
            "install from OpenMOSS official sources."
        ),
        capabilities=BaseCapabilities(
            # preview_variant="taef2" (diffusers-ui-j2a): MOSS-Image denoises in
            # the FLUX.2 latent space — upstream taesd maps FLUX.2/MOSS-Image to
            # taef2. Diffusion latents are 2×2-patchified (B,128,H/16,W/16);
            # preview.py unpatchifies to the VAE grid WITHOUT the pipeline's
            # batch-norm denormalization (the tiny net consumes raw diffusion
            # latents — madebyollin's own wrapper installs an identity BatchNorm
            # to prove it). step_callback=False ⇒ frames are emitted from the
            # worker's combined cancel/x̂₀-stash scheduler wrapper.
            resolution_step=16, preview_variant="taef2", scheduler_swap=False, step_callback=False,
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True,
        ),
        class_names=("MOSSImagePipeline",),
        file_signatures=("pipeline_moss_image.py",),
        name_patterns=("moss",),
        default_steps=50,
        default_cfg=3.0,
        loader_kind="modern",
        # Per-module dtypes from the model card: bf16 DiT + LLM encoder, fp32
        # FLUX.2 VAE. The mixed dtype must stay exactly as shipped.
        dtype={"default": "bfloat16", "vae": "float32"},
        quantizable_components=("transformer", "text_encoder"),
        sampler_family="flow",
        custom_pipeline="pipeline_moss_image",
        # pipeline_moss_image.py (verified Dec 2026 against OpenMOSS-Team/
        # MOSS-Image-Base source) has no pipeline-level LoRA API, but its
        # MOSSImageTransformer is a plain diffusers ModelMixin — so the worker
        # injects PEFT adapters at transformer level (diffusers-ui-pg6).
        lora_target="transformer",
        reinit_scheduler=True,
        default_vae_tiling=True,
        load_error_hint=(
            "openmoss requires CUDA — check (1) diffusers/transformers/torch "
            "versions against the model card, (2) repo accessibility / "
            "hf_api_key."
        ),
    ),
    # zimage — added as the epic's proof that ONE declarative entry is enough
    # (diffusers-ui-hrp.4): detection, install/validation, UI defaults, worker
    # capabilities, and int8/int4 quantization all fall out of this row alone.
    "zimage": BaseSpec(
        id="zimage",
        label="Z-Image",
        badge_label="Z-Image",
        # Apache 2.0, ungated — no install hint needed.
        # preview_variant="taef1" (diffusers-ui-j2a, superseding the "vae" path
        # from diffusers-ui-bi4): Z-Image ships the actual FLUX.1-dev VAE, and
        # madebyollin's taef1 tiny decoder is trained against that latent space
        # (upstream taesd README names Z-Image explicitly). preview.py feeds it
        # the scheduler's raw x̂₀ and falls back to the pipeline's resident VAE
        # when the weights or the decode are unavailable.
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant="taef1", scheduler_swap=False, step_callback=True,
            # compel=True since diffusers-ui-xt4: Compel 2.7's CompelForZImage
            # wraps parsed prompt branches in the Qwen3 chat template and
            # mirrors ZImagePipeline._encode_prompt (penultimate non-normalized
            # hidden states, 512-token truncation, pad trimming), so weighted
            # syntax works without changing plain-prompt outputs. krea2/openmoss
            # stay False — that library has no wrappers for their pipelines yet.
            compel=True, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True, nag=True,
        ),
        class_names=("ZImagePipeline",),
        name_patterns=("z-image", "zimage", "z_image"),
        default_steps=28,
        default_cfg=4.0,
        # Official Tongyi-MAI/Z-Image-Turbo model card: 9 steps, guidance 0.0.
        # Turbo is a TDM-style distillation — CFG is baked in, so the row
        # LOCKS cfg to 0 (diffusers-ui-zqz); the base's default_cfg=4.0 stays
        # available for future non-distilled Z-Image checkpoints.
        variant_defaults=(VariantDefault("turbo", 9, 0.0, cfg_locked=True),),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=("transformer", "text_encoder"),
        sampler_family="flow",
        # mzbac/Z-Image-Turbo-8bit and the rest of the MLX-affine family load
        # through the hand-assembled path in loader._load_prequant_affine_pipeline
        # (diffusers-ui-r5y): the snapshot has no diffusers weight filenames and
        # its Linear weights are U32-packed int8 triples, so from_pretrained
        # cannot read it. The official repo's model_index.json in that family is
        # wrong too (it declares QwenImagePipeline), hence the explicit class.
        prequant_affine=PrequantAffine(
            pipeline_class="ZImagePipeline",
            te_fallback="Tongyi-MAI/Z-Image-Turbo",
        ),
    ),
    "sana": BaseSpec(
        id="sana",
        label="SANA",
        badge_label="sana",
        capabilities=BaseCapabilities(
            resolution_step=32, preview_variant="sana", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=False, fp16_autocast=False, img2img=True, loras=True,
            merges=True, quantization=True, trained_null=True,
        ),
        name_patterns=("sana",),
        loader_kind="sana",
        dtype="bfloat16",
        # SANA is a linear-flow transformer: its serialized scheduler config
        # says prediction_type="flow_prediction", and _apply_scheduler copies
        # that config into whichever scheduler the request names. An
        # epsilon-family sampler (the queue-wide "euler_a" default) therefore
        # constructs fine and dies mid-denoise (diffusers-ui-43e).
        sampler_family="flow",
        img2img_impl="precomputed_timesteps",
    ),
    "sdxl": BaseSpec(
        id="sdxl",
        label="SDXL",
        badge_label="sdxl",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sdxl", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        name_patterns=("xl", "sdxl"),
        loader_kind="legacy_sd",
        img2img_impl="native",
    ),
    "sd-2": BaseSpec(
        id="sd-2",
        label="SD 2.x",
        badge_label="sd-2",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        name_patterns=("2.0", "2-", "sd2"),
        loader_kind="legacy_sd",
        img2img_impl="native",
    ),
    "sd-1": BaseSpec(
        id="sd-1",
        label="SD 1.x",
        badge_label="sd-1",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        # No name patterns: sd-1 is the scanner's fallback for unknown names.
        loader_kind="legacy_sd",
        img2img_impl="native",
    ),
}


def spec_for(base: str) -> BaseSpec:
    """Return the spec for ``base``. Unknown bases raise KeyError."""
    try:
        return BASE_SPECS[base]
    except KeyError:
        raise KeyError(
            f"Unknown model base {base!r}: no BaseSpec entry "
            f"(known: {', '.join(BASE_SPECS)})"
        ) from None


def all_base_specs() -> list[BaseSpec]:
    """All specs in specificity order (also the frontend dropdown order)."""
    return list(BASE_SPECS.values())


def samplers_for_base(base: str) -> tuple[str, ...]:
    """Samplers ``base`` can denoise with, preference-ordered.

    Index 0 is the default the UI selects and that ``enqueue_batch`` fills in
    when the request omits ``sampler``. Unknown bases raise (like ``spec_for``).
    """
    return _SAMPLER_FAMILIES[spec_for(base).sampler_family]


def default_sampler_for_base(base: str) -> str:
    """The first allowed sampler of ``base`` — see ``samplers_for_base``."""
    return samplers_for_base(base)[0]


def sampler_conflict_error(base: str, sampler: str) -> str | None:
    """Return a human-readable error when ``sampler`` cannot run ``base``.

    ``None`` means the pair is fine. Only meaningful for bases whose scheduler
    the worker actually replaces (``capabilities.scheduler_swap``): a swap-less
    base keeps its serialized scheduler and ignores the sampler entirely, so a
    foreign name there is inert rather than fatal — callers gate on that.
    """
    allowed = samplers_for_base(base)
    if sampler in allowed:
        return None
    family = spec_for(base).sampler_family
    if sampler not in EPSILON_SAMPLERS and sampler not in FLOW_MATCH_SAMPLERS:
        return (
            f"Unknown sampler {sampler!r} — this app knows: "
            f"{', '.join(EPSILON_SAMPLERS + FLOW_MATCH_SAMPLERS)}."
        )
    return (
        f"Sampler {sampler!r} cannot run base {base!r}: a {family}-prediction "
        f"base only runs {', '.join(allowed)}. Omit 'sampler' to get the "
        f"default ({default_sampler_for_base(base)!r})."
    )


def cfg_constraint_for(
    base: str,
    model_name: str | None,
    *,
    cfg_locked: bool | None = None,
) -> float | None:
    """The CFG the model *must* run with, or ``None`` = the user's choice.

    When ``cfg_locked`` is explicitly set on a ``ModelEntry``, it is
    authoritative: ``False`` unlocks CFG regardless of model name; ``True``
    locks CFG to the matching ``VariantDefault.cfg`` if present, else ``0.0``.
    When ``cfg_locked`` is ``None`` (legacy entries without the flag), falls
    back to matching ``VariantDefault`` rows (name-substring match, first row
    wins) that carry ``cfg_locked=True``. Unknown bases raise (like
    ``samplers_for_base``).
    """
    spec = spec_for(base)
    if cfg_locked is False:
        return None
    name = (model_name or "").lower()
    matched_cfg: float | None = None
    if name:
        for variant in spec.variant_defaults:
            if variant.substring in name:
                if variant.cfg_locked:
                    matched_cfg = variant.cfg
                break
    if cfg_locked is True:
        return matched_cfg if matched_cfg is not None else 0.0
    return matched_cfg


def cfg_conflict_error(
    base: str,
    model_name: str | None,
    cfg: float,
    *,
    cfg_locked: bool | None = None,
) -> str | None:
    """Return a human-readable error when ``cfg`` cannot run ``model_name``.

    ``None`` means the pair is fine. Mirrors ``sampler_conflict_error``: it is
    the API's pre-inference rejection message (see ``enqueue_batch``), so a
    bad CFG is a 422 at submission instead of a corrupted render minutes
    later (diffusers-ui-zqz).
    """
    constraint = cfg_constraint_for(base, model_name, cfg_locked=cfg_locked)
    if constraint is None or abs(cfg - constraint) < 1e-6:
        return None
    return (
        f"Model {model_name!r} (base {base!r}) is distilled to run with CFG "
        f"{constraint:g} — the guidance is baked into its weights, a different "
        f"value re-adds the uncond branch the distillation removed. Set 'cfg' "
        f"to {constraint:g}."
    )


def video_frames_conflict_error(base: str, num_frames: int) -> str | None:
    """Return a human-readable error when ``num_frames`` violates ``base``'s
    video frame cadence ``frame_step * k + frame_offset`` (e.g. 4k+1 for Wan).

    ``None`` means the value is legal (or ``base`` is not a video base).
    """
    spec = spec_for(base)
    caps = spec.capabilities
    if caps.media_type != "video":
        return None
    if num_frames < caps.frame_offset or (num_frames - caps.frame_offset) % caps.frame_step != 0:
        return (
            f"num_frames={num_frames} is invalid for video base {base!r}: "
            f"must satisfy {caps.frame_step}*k + {caps.frame_offset} "
            f"(e.g. 17, 33, 49, 65, 81, 121)."
        )
    return None


def spec_to_public_dict(spec: BaseSpec) -> dict:
    """JSON-safe projection of a spec for ``GET /api/v2/models/bases``.

    Deliberately omits loader internals (loader_kind, dtype,
    quantizable_components, custom_pipeline, …) — the frontend only needs
    identity, detection patterns, sampling defaults, and capabilities.
    Capability keys are camelCase to match ``frontend/bases.js``.
    """
    caps = spec.capabilities
    return {
        "id": spec.id,
        "label": spec.label,
        "badge_label": spec.badge_label,
        "install_hint": spec.install_hint,
        "name_patterns": list(spec.name_patterns),
        "default_steps": spec.default_steps,
        "default_cfg": spec.default_cfg,
        "variant_defaults": [
            {"substring": v.substring, "steps": v.steps, "cfg": v.cfg,
             "cfg_locked": v.cfg_locked}
            for v in spec.variant_defaults
        ],
        # Preference-ordered samplers for this base (index 0 = the default the
        # Generate panel selects and enqueue_batch fills in) — see
        # EPSILON_SAMPLERS / FLOW_MATCH_SAMPLERS.
        "allowed_samplers": list(samplers_for_base(spec.id)),
        "allowed_quantizations": (
            list(spec.allowed_quantizations)
            if spec.allowed_quantizations is not None
            else (["int8", "int4"] if caps.quantization else [])
        ),
        "capabilities": {
            "resolutionStep": caps.resolution_step,
            "preview": caps.preview_variant,
            "schedulerSwap": caps.scheduler_swap,
            "stepCallback": caps.step_callback,
            "compel": caps.compel,
            "cfgRescale": caps.cfg_rescale,
            "img2img": caps.img2img,
            "negativePrompt": caps.negative_prompt,
            # Which img2img mode the worker runs (see BaseSpec.img2img_impl) —
            # the UI hides controls the mode ignores (Strength for
            # "reference_edit", diffusers-ui-2xi.2). null = no img2img.
            "img2imgImpl": spec.img2img_impl,
            "loras": caps.loras,
            "merges": caps.merges,
            "quantization": caps.quantization,
            "trainedNull": caps.trained_null,
            "nag": caps.nag,
            "mediaType": caps.media_type,
            "frameStep": caps.frame_step,
            "frameOffset": caps.frame_offset,
            "defaultFrames": caps.default_frames,
            "defaultFps": caps.default_fps,
        },
    }
