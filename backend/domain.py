from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal


class GenerationCancelled(Exception):
    """Raised inside a pipeline step callback to abort an in-flight generation
    when the user requests cancellation.  Caught explicitly in
    PipelineWorker._run_batch before the generic Exception handler so that
    OOM and real errors are still properly distinguished."""

class TIStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"

@dataclass
class TIState:
    status: TIStatus = TIStatus.IDLE
    config_name: str = ""
    current_step: int = 0
    total_steps: int = 0
    current_epoch: int = 0
    total_epochs: int = 0
    steps_in_epoch: int = 0
    total_steps_in_epoch: int = 0
    train_loss: float = 0.0
    val_loss: float | None = None
    lr: float = 0.0
    elapsed_seconds: float = 0.0
    samples: list[str] = field(default_factory=list)  # validation image names
    error: str | None = None
    embedding_name: str = ""  # name of saved embedding file
    generating_samples: bool = False  # True when on-demand sample generation is running

Sampler = Literal[
    'dpmpp_sde_k', 'dpmpp_sde', 'dpmpp_2m_sde_k', 'dpmpp_2m_sde',
    'dpmpp', 'dpmpp_2m', 'dpmpp_3m', 'euler', 'euler_a', 'ddim', 'lms', 'kdpm_2_a',
    'euler_flowmatch_dynshift', 'euler_flowmatch_shift1', 'euler_flowmatch_shift8'
]

# What conditions the uncond (CFG-negative) branch when the item's negative
# prompt is BLANK (diffusers-ui-gs7):
#   "trained" — the base's trained CFG null, if the loader recovered one (SANA's
#               transformer ``y_embedding`` buffer — what the model actually saw
#               during CFG-drop training). Falls back to "empty" when absent.
#   "empty"   — the text encoder's embedding of the empty string "" (the classic
#               ComfyUI/A1111 negative).
# Bases without a trained null (everything except SANA today) ignore the value:
# their only unconditional is the encoded string.
NullConditioning = Literal['trained', 'empty']


@dataclass
class LoRAEntry:
    key: str               # stable UUID, generated on registration
    name: str              # display name (independent of filename/folder on disk)
    filename: str          # e.g. "add_detail.safetensors" or "pytorch_lora_weights.safetensors"
    path: str              # absolute path on disk
    base_models: list[str] = field(default_factory=list)  # detected compatibility ["sd-1", "sdxl", etc.]


@dataclass
class GenerationParams:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    seed: int
    steps: int
    cfg: float
    cfg_rescale_multiplier: float
    sampler: Sampler
    model_key: str               # key into models.json
    board_id: str | None = None  # target
    prediction_type: str = 'default'  # 'default' = don't override; else e.g. 'epsilon', 'v_prediction', 'flow_prediction'
    init_image: str | None = None   # image_name from gallery, or uploaded filename
    # Extra reference images beyond the primary (init_image), in prompt order
    # (diffusers-ui-2xi.5). Only meaningful on bases whose img2img_impl is
    # "reference_edit" (FLUX.2 Klein), whose __call__ reads
    # ``image=[ref1, ref2, …]`` as multiple references for ONE generation —
    # hence ONE shared list per pipeline call, never one-per-batch-item.
    reference_images: list[str] = field(default_factory=list)
    strength: float = 0.75          # 0.0–1.0 how much noise to add
    source_width: int | None = None   # pixel dimensions of the init_image
    source_height: int | None = None
    crop_left: float = 0.0          # normalized 0-1 crop rect
    crop_top: float = 0.0
    crop_width: float = 0.0         # 0 = no crop (backward compat)
    crop_height: float = 0.0
    lora_keys: list[str] = field(default_factory=list)       # filenames
    lora_strengths: list[float] = field(default_factory=list) # parallel list, same length
    # Per-generation CFG-null choice (only meaningful for bases with the
    # `trained_null` capability — SANA; see NullConditioning).
    null_conditioning: NullConditioning = 'trained'
    # ── Normalized Attention Guidance (diffusers-ui-cx3) ──────────────────
    # Negative guidance inside attention features, for CFG-free runs on bases
    # with the `nag` capability (Z-Image). The worker activates it only when
    # cfg <= 1.0, the negative prompt is non-blank and nag_scale > 1.0 —
    # otherwise these values are inert (kept for resubmit/adopt).
    #   nag_scale: extrapolation strength (UI knob "NAG Strength", 1.0 = off)
    #   nag_tau:   per-token L1 norm-ratio clamp on the extrapolated features
    #   nag_alpha: blend back toward the unguided output
    nag_scale: float = 3.0
    nag_tau: float = 2.5
    nag_alpha: float = 0.25
    # Video generation parameters (diffusers-ui-dok.1) — None for image bases.
    num_frames: int | None = None
    fps: int | None = None


@dataclass(frozen=True)
class CriticalParams:
    """Params that must match for items to be batched together."""
    width: int
    height: int
    steps: int
    cfg: float
    cfg_rescale_multiplier: float
    sampler: str
    model_key: str
    prediction_type: str = 'default'
    # img2img: the worker loads batch[0]'s init_image once per pipeline call
    # (bases take it as a SINGLE image or reference list — diffusers-ui-2xi.2),
    # so items with different sources (or different strengths on the bases that
    # read one) must never share a batch.
    init_image: str | None = None
    strength: float = 0.75
    # Multi-reference (diffusers-ui-2xi.5): the worker concatenates Klein's
    # references in ORDER along the token sequence, so the ordered list is part
    # of the pipeline-call identity — items with different references (or the
    # same references reordered) must not share a batch. Kept as a tuple so the
    # frozen dataclass stays hashable; an empty tuple groups with the primary-
    # only case (no references beyond init_image).
    reference_images: tuple[str, ...] = ()
    lora_keys: tuple[str, ...] = ()
    lora_strengths: tuple[float, ...] = ()
    # NOTE: `null_conditioning` is deliberately absent. The trained-null swap is
    # applied per batch row in compel_encoder.apply_sana_trained_null, so a
    # single pipeline call can serve items that disagree — batching them together
    # is a win, not a correctness risk.
    # NAG is the opposite case (diffusers-ui-cx3): one attention-processor
    # configuration per pipeline call, so an item with a blank negative
    # (nag_active False — must never pay NAG overhead) or a different strength
    # cannot share a batch with an active-NAG item. The three values are only
    # compared when nag_active is True (get_critical_params normalises them to
    # the defaults for inactive items so inert differences don't split batches).
    nag_active: bool = False
    nag_scale: float = 1.0
    nag_tau: float = 2.5
    nag_alpha: float = 0.25
    # Video generation params (diffusers-ui-dok.1): items with different frame
    # counts or fps must never share a batch.
    num_frames: int | None = None
    fps: int | None = None


class ItemStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Simple incrementing ID (sufficient for a local app)
_counter = 0


def _next_id() -> int:
    global _counter
    _counter += 1
    return _counter


def _init_counter(min_value: int) -> None:
    """Ensure the counter never produces IDs ≤ min_value.
    Called at startup after restoring persisted items."""
    global _counter
    if min_value > _counter:
        _counter = min_value


@dataclass
class QueueItem:
    params: GenerationParams
    item_id: int = field(default_factory=_next_id)
    status: ItemStatus = ItemStatus.PENDING
    output_image_name: str | None = None
    error: str | None = None
    # priority_value: the sole ordering rank — higher numbers render/process
    # earlier; FIFO by submission serial within equal priority.  (There is no
    # separate "run now" flag; move-to-front bumps this value.)
    priority_value: int = 1

    def __post_init__(self):
        if self.priority_value is None:
            self.priority_value = 1
    created_at: datetime | None = field(default_factory=datetime.utcnow)


@dataclass
class MergeComponent:
    """One component of a model merge (weighted alpha)."""
    key: str          # registry key of a component model
    weight: float     # alpha (default 1.0)


def infer_source_type(source: str) -> Literal["hf_repo_id", "local_path"]:
    """Infer whether *source* looks like a local filesystem path or an HF repo ID."""
    s = source.strip()
    if (
        s.startswith(("/", "~", "./", "../", "\\"))
        or (len(s) >= 2 and s[1] == ":" and s[0].isalpha())
    ):
        return "local_path"
    return "hf_repo_id"


@dataclass
class RemoteModelSource:
    """Per-remote-backend source override for a registered model."""
    source: str
    source_type: Literal["hf_repo_id", "local_path"] = "local_path"

    def __post_init__(self) -> None:
        self.source = str(self.source).strip()
        if self.source_type not in ("hf_repo_id", "local_path"):
            self.source_type = infer_source_type(self.source)


# ---------------------------------------------------------------------------
# Shared quantization validation (created by diffusers-ui-2e7.8; krea2's
# diffusers-ui-004.8 reuses this constant — do NOT define another one).
# The only quantization settings the loaders honor; enforced for EVERY base at
# registry time so a bogus value (e.g. 'fp8') can never silently load
# unquantized. Whether a base's loader does anything with it is a separate
# question (capabilities.py `quantization` row + the registry's pending guard).
# ---------------------------------------------------------------------------
VALID_QUANTIZATIONS: set[str | None] = {None, "int8", "int4", "fp8_int8"}


def _normalize_aliases(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        cleaned = str(item).strip()
        if not cleaned:
            continue
        folded = cleaned.lower()
        if folded not in seen:
            seen.add(folded)
            out.append(cleaned)
    return out


def _normalize_remote_sources(
    raw: dict[str, RemoteModelSource | dict | str] | None,
) -> dict[str, RemoteModelSource]:
    if not raw:
        return {}
    out: dict[str, RemoteModelSource] = {}
    for backend_id, val in raw.items():
        bid = str(backend_id).strip()
        if not bid or val is None:
            continue
        if isinstance(val, RemoteModelSource):
            if val.source:
                out[bid] = val
        elif isinstance(val, str):
            src = val.strip()
            if src:
                out[bid] = RemoteModelSource(source=src, source_type=infer_source_type(src))
        elif isinstance(val, dict):
            src = str(val.get("source") or "").strip()
            if src:
                st = val.get("source_type")
                if st not in ("hf_repo_id", "local_path"):
                    st = infer_source_type(src)
                out[bid] = RemoteModelSource(source=src, source_type=st)
    return out


@dataclass
class ModelEntry:
    key: str                             # stable UUID, generated on first registration
    name: str                            # user-facing label
    # Legal values are the ids in backend/model_registry/bases.py BASE_SPECS —
    # validated in ModelRegistry.register_new(), not a hardcoded Literal, so
    # adding a base never touches this file.
    base: str
    source: str                          # HF repo ID ("stabilityai/...") or absolute local path
    source_type: Literal['hf_repo_id', 'local_path']
    hf_api_key: str | None = None        # stored only if user provided one
    quantization: str | None = None      # validated against VALID_QUANTIZATIONS; honored by sana/openmoss loaders
    vae_tiling: bool = False             # enable VAE tiling on load (lower VRAM)
    use_compel: bool = True    # encode prompts via Compel (weighted syntax, long prompts)
    # Per-model CFG lock (None = legacy entry, fall back to BaseSpec variant_defaults;
    # True = guidance-distilled / locked to CFG=0; False = explicitly unlocked).
    cfg_locked: bool | None = None
    merge: list[MergeComponent] | None = None   # present only on merge entries
    # Composed models (diffusers-ui-dox): absolute path to a .safetensors holding
    # a SanaTransformer2DModel state dict that PipelineLoader swaps into the base
    # pipeline's transformer at load time. Mutually exclusive with `merge`.
    transformer_override: str | None = None
    kind: str = "model"                  # 'model' or 'lora' (scan candidates only)
    # Explicit aliases (short slugs, foreign UUIDs from synced instances, etc.)
    aliases: list[str] = field(default_factory=list)
    # Optional canonical HuggingFace repo ID (useful when primary `source` is a local path)
    hf_id: str | None = None
    # Per-remote-backend source overrides: backend_id -> RemoteModelSource
    remote_sources: dict[str, RemoteModelSource] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.merge is not None:
            self.merge = [
                c if isinstance(c, MergeComponent) else MergeComponent(**c)
                for c in self.merge
            ]
        self.aliases = _normalize_aliases(self.aliases)
        if self.hf_id is not None:
            cleaned_hf = str(self.hf_id).strip()
            self.hf_id = cleaned_hf or None
        self.remote_sources = _normalize_remote_sources(self.remote_sources)

    @property
    def effective_hf_id(self) -> str | None:
        """Canonical HF repo ID: explicit ``hf_id``, else ``source`` when HF-backed."""
        if self.hf_id:
            return self.hf_id
        if self.source_type == "hf_repo_id" and self.source:
            return self.source
        return None

    def source_for_backend(
        self, backend_id: str | None
    ) -> tuple[str, Literal["hf_repo_id", "local_path"]]:
        """Return ``(source, source_type)`` to use on *backend_id*, applying overrides."""
        if backend_id and backend_id in self.remote_sources:
            override = self.remote_sources[backend_id]
            return override.source, override.source_type
        return self.source, self.source_type


# ---------------------------------------------------------------------------
# Test helpers (also used in app code that needs default params)
# ---------------------------------------------------------------------------

def make_params(**overrides) -> GenerationParams:
    """Build a valid GenerationParams with sensible defaults."""
    defaults = dict(
        prompt="test prompt",
        negative_prompt="",
        seed=42,
        width=512,
        height=512,
        steps=20,
        cfg=7.5,
        cfg_rescale_multiplier=0.0,
        sampler="euler_a",
        model_key="test_model",
        init_image=None,
        strength=0.75,
        crop_left=0.0,
        crop_top=0.0,
        crop_width=0.0,
        crop_height=0.0,
    )
    return GenerationParams(**{**defaults, **overrides})

