# diffusers-ui — Agent Guidance

## Remote GPU

Do not download large model files here. Instead use the remote GPU at

`ssh -S /tmp/ed_gpu_ssh/ssh.sock -o BatchMode=yes 83.195.111.70`

Check for contention (nvidia-smi or a torch lib call) before launching memory heavy processes.

## Split Thin-Client / Remote Render Pool (`diffusers-ui-tqm`)

- **Modes (`DIFFUSERS_UI_MODE`)**: `auto` (default — local when `torch` is installed and no remote pool is active; thin-client when `torch` is absent or enabled remote backends exist in `render_backends.json`), `local`, or `remote` (forces thin-client even when `torch` is installed). Lightweight thin-client deps live in `requirements-thin.txt`. In thin-client mode, `PipelineLoader`, `TITrainer`, and `BSFService` are skipped (training/BSF endpoints return 501 / disabled and the TI Training tab is hidden).
- **RenderBackend abstraction (`backend/render_backend/`)**: `PipelineWorker` consumes a `RenderEvent` async stream from `RenderBackend` (`LocalRenderBackend` in-process vs `RemotePoolBackend` over HTTP/NDJSON). `BackendLifecycle` (`ManualLifecycle` no-op in v1) is wired into the acquire path for future Vast.ai/RunPod start/stop hooks.
- **Standalone render node (`backend/render_node/app.py`)**: run on each GPU box via `DIFFUSERS_UI_RENDER_TOKEN=<tok> uvicorn backend.render_node.app:app --host 127.0.0.1 --port 8766` and forward over SSH (`ssh -N -L 8766:127.0.0.1:8766 user@gpu-box`). Checks `torch.cuda.mem_get_info()` and returns `503 gpu_busy` if external VRAM contention prevents safe `bs=1` rendering; returns `404 model_unavailable` for missing local paths; auto-downloads HF repos using the GPU box's own `HF_TOKEN`.
- **Failover & asset sync**: `RemotePoolBackend` round-robins across enabled nodes, probing `GET /status` for `max_batch_size` before `dequeue_matching()` locally. Unreachable hosts, `503 gpu_busy`, `404 model_unavailable`, and mid-batch stream disconnects cool down the node and return items to `pending` (never `failed`), broadcasting `render_pool_status` with backoff countdown + manual `POST /api/v1/render-backends/retry_now`. Thin client is master for LoRAs, TI embeddings, and init/ref images, syncing only missing SHA-256 hashes via `POST /assets/check` + `PUT /assets/{kind}/{sha256}` (keyed by `(path, mtime_ns, size)` so overwritten LoRAs re-sync automatically).

## Run

```bash
uv sync
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8765 --reload
# Open http://localhost:8765
```

## Test

```bash
uv run pytest                              # all tests
uv run pytest tests/unit/                  # unit only (no DB needed)
uv run pytest tests/integration/           # integration (fast, uses in-memory SQLite)
uv run pytest tests/integration/test_api_queue.py -k test_cancel  # single test
```

Tests use `pytest-asyncio` with `asyncio_mode = auto` (configured in `pyproject.toml`). The `client` fixture in `tests/conftest.py` wires up a real FastAPI app with mocks — no GPU required. JS in `frontend/` is not linted. Do NOT run `uv run ruff check` — the repo has many pre-existing lint errors that are intentionally left unfixed.

## Architecture

- **Single-page app** — no bundler, no npm. Frontend is Alpine.js (loaded from `frontend/vendor/`) in a single `index.html`. All JS lives in `frontend/*.js` — edit directly, reload to see changes.
- **Backend** — FastAPI with module-level singletons wired in `backend/main.py` via `app.state`. Key singletons: `QueueManager`, `ModelRegistry`, `PipelineLoader`, `PreviewBroadcaster`, `PipelineWorker`.
- **No REST polling for queue updates** — the frontend relies on WebSocket events (`queue_item_completed`, `queue_item_cancelled`, etc.) pushed from `PreviewBroadcaster.broadcast_event()`. The `ws-gallery-event` DOM event bridges WS → Alpine.
- **Alpine component registration** — always use `x-data="componentName()"` with parentheses (direct function call from a global `function` declaration). Do NOT use `Alpine.data()` registration with bare `x-data="componentName"`; the `alpine:init` event can fire before the registration callback runs, causing "not defined" errors.
- **Gallery board dropdowns are shared** — all three custom pickers (Generate "Target Gallery", gallery header `#board-select`, move dialog) instantiate the same `boardDropdown(cfg)` factory (`frontend/boardDropdown.js`); the per-site markup is identical except the `x-data` config closures (`items`/`selected`/`onSelect`). Behavior: opening focuses a type-to-filter input and highlights the current selection, scrolled into view (Generate → the persisted `targetBoardId`; header → the open `selectedBoardId`; move dialog → the remembered `_moveTargetBoardId`, persisted as `move:target` in the gallery UI-state blob and pre-selected by `openMoveModal()`). Arrow keys move the highlight (clamped, no wrap), Enter selects it; Esc clears the filter, then closes (stopPropagation'd so it never reaches the move-modal Esc handler in `gallery.js`). The menu is `position: fixed`, placed from the trigger rect — never reintroduce `position: absolute` menus inside modals/scroll panels (`.modal-box { overflow: hidden }` truncates them).
- **Per-base metadata lives in ONE declaration** — `backend/model_registry/bases.py` (`BASE_SPECS`, a `BaseSpec` per base) owns capability rows, scanner detection rules, install hints, sampling defaults (incl. `turbo`-style name variants and the per-base allowed sampler list), and loader config. `backend/pipeline/capabilities.py` derives `CAPABILITIES` from it; the scanner projects its detection rules into lookup tables; `GET /api/v2/models/bases` serves it and `frontend/bases.js` hydrates the UI from that endpoint. Adding a modern diffusers base = one `BaseSpec` entry + a test fixture, nothing else.
- **Cross-component state** — the `app()` and `gallery()` Alpine components talk exclusively via `window.dispatchEvent(new CustomEvent(...))`. Don't try to share data directly.

## Key files

| File | Role |
|---|---|
| `backend/main.py` | App factory, lifespan (worker start/stop), singleton wiring |
| `backend/domain.py` | Core models (`QueueItem`, `ImageGenerationParams`, `ItemStatus`, `GenerationCancelled`) |
| `backend/queue/manager.py` | In-memory deque + async SQLite persistence |
| `backend/pipeline/worker.py` | Background asyncio worker — drains queue, runs diffusers pipeline |
| `backend/api/queue.py` | Queue API routes (`/api/v1/queue/default/...`) |
| `backend/api/websocket.py` | WebSocket endpoint + broadcaster forwarding |
| `backend/config.py` | Singleton settings — auto-detects CUDA/MPS/CPU |
| `backend/model_registry/loader.py` | Load/unload — generic `_load_modern_pipeline()` for `loader_kind="modern"` bases |
| `backend/model_registry/bases.py` | `BASE_SPECS` — single declarative source of truth per model base |
| `backend/model_registry/null_embed.py` | SANA `y_embedding` sidecar probe + range-read extraction + background jobs (diffusers-ui-0p6) |
| `backend/model_registry/scanner.py` | `scan_hf_cache()` + recursive `scan_local_dir()`; returns scan candidates |
| `backend/api/loras.py` | LoRA discovery + install endpoints |
| `frontend/index.html` | Single-page HTML with Alpine `x-data`, `x-show`, `@click` etc. |
| `frontend/app.js` | Main `app()` Alpine component (~960 lines) |
| `frontend/gallery.js` | Gallery `gallery()` component |
| `frontend/boardDropdown.js` | Shared `boardDropdown()` picker component (all three gallery dropdowns) |
| `frontend/preview.js` | WebSocket client for live preview frames |
| `frontend/style.css` | Design system (~1550 lines) |

## Cancellation

- **Cancel in-flight generation**: `PUT /api/v1/queue/default/cancel_current` — sets a `threading.Event` on the worker, `on_step` callback raises `GenerationCancelled` on the next denoising step.
- Cancel a **pending** item: `DELETE /api/v1/queue/default/i/{item_id}`.
- The frontend cancel button (`.btn-cancel`) is shown when `isGenerating` is true.

## API endpoints

- `POST /api/v1/queue/default/enqueue_batch` — the primary generation endpoint. Accepts native format or legacy InvokeAI graph format (auto-detected by presence of `batch.graph`).
- `GET /api/v1/queue/default/` — list all items with status.
- `PUT /cancel_current` — cancel in-flight generation.
- `PUT /clear` — cancel all pending items.
- `PUT /prune` — remove terminal (completed/failed/cancelled) items from tracking.
- `POST /i/{item_id}/resubmit` — re-enqueue any item.
- LoRA endpoints (`/api/v1/loras/`): `GET /` lists `.safetensors`/`.pt` files in `settings.loras_dir`; `POST /install` copies a weight file (or folder with `pytorch_lora_weights.safetensors`) into `loras_dir`.
- Models endpoints (`/api/v2/models/`): `GET /bases` serves the `BaseSpec` registry (labels, install hints, sampling defaults, capabilities) that drives the frontend's base dropdowns and controls.
- Full API reference in `README_API.md`.

## Notable gotchas

- The `PipelineWorker._run_batch` runs inference in a thread pool via `asyncio.to_thread(_run_pipeline)` — the step callback `on_step` must use thread-safe patterns (e.g. `threading.Event`, not `asyncio.Event`).
- Database uses SQLAlchemy async with `aiosqlite`. Schema migrations are done inline in `backend/gallery/db.py:_apply_inline_migrations()` — there's also an Alembic setup but it's unused for main tables.
- Resolution step is declared per base in its `BaseSpec` capabilities row: 8 for SD1/SDXL, 32 for SANA, 16 for the flow-match modern bases (krea2/openmoss/zimage/flux2_klein). The frontend snaps width/height via `snapResolution()` using the step from `GET /api/v2/models/bases`.
- Bases with `step_callback: False` (currently openmoss — its remote-code `__call__` doesn't accept `callback_on_step_end`) do in-flight cancel + progress via a temporary `pipeline.scheduler.step` wrapper in `_run_pipeline` instead. Never pass the callback kwargs to such pipelines.
- The flow-match bases (krea2/openmoss/zimage/flux2_klein) ignore sampler swap, `prediction_type` and `cfg_rescale` (controls hidden in the UI; `scheduler_swap: False` keeps their tuned schedulers untouched — since diffusers-ui-zqz the Sampler select is gated on that same capability flag, because an inert name there is only noise; diffusers-ui-mlw gates the gallery info overlay's Sampler **and** Prediction Type rows on it too, since `_run_batch` ignores both for swap-less bases). **Compel** is per-base instead: zimage declares `compel=True` (diffusers-ui-xt4 — compel 2.7's `CompelForZImage` mirrors `ZImagePipeline._encode_prompt`: Qwen3 chat template with `enable_thinking`, penultimate non-normalized hidden states, 512-token truncation, list-of-tensor unpadded rows passed as `prompt_embeds`/`negative_prompt_embeds`; requires the sibling `../compel` wheel until 2.7 ships to PyPI); krea2/openmoss keep `compel=False` (no wrapper exists upstream, controls stay hidden). **NAG** (diffusers-ui-cx3) is declared the same way: `BaseCapabilities.nag` (served as `capabilities.nag`, true on zimage only) gates the whole feature. `backend/pipeline/nag.py` implements Normalized Attention Guidance — negative guidance *inside* the attention features for CFG-free runs (`apply_nag` math + `nag_context`, which precomputes the negative text rows via the transformer's own `cap_embedder`/`context_refiner`, then wraps every main `ZImageTransformer2DModel` block forward to run one extra image-query attention over `[image, negative_text]` and guides the image-token slice only; positive rows first when CFG doubles the batch; hooks removed in `finally`). Activation lives in ONE predicate pair: `batcher.nag_requested(params)` (cfg ≤ 1.0 ∧ non-blank negative ∧ nag_scale > 1.0 — also drives the `CriticalParams` batch grouping) and `worker._should_use_nag(caps, params)` (adds `caps.nag`). The UI's negative box + NAG Strength knob show via `nagControlsVisible()`; the gallery columns `nag_scale/nag_tau/nag_alpha` are recorded **only when the hook actually ran** (from `_NagState.applied`, mirroring the null_conditioning "describes the render" rule). img2img **fails fast** with `unsupported_feature_error` on bases without a mode — never silently ignore it; the mode itself is the `BaseSpec.img2img_impl` row (diffusers-ui-2xi.2, derived into `capabilities._IMG2IMG_IMPLS` and served as `capabilities.img2imgImpl`): `"native"` = `image`+`strength`, `"precomputed_timesteps"` = sana's schedule truncation, `"reference_edit"` = the ordered `image=[primary, …params.reference_images]` list — a SINGLE `PIL.Image` when there are no extras, since a LIST means multiple references for ONE generation, never one-per-batch-item (2xi.2) — and **no** `strength` kwarg; the UI hides the Strength slider via `img2imgStrengthApplies()`, and `CriticalParams` groups on `init_image`+`strength`+`reference_images` because one pipeline call carries one shared reference set (multi-reference `reference_images: list[str]` is reference_edit-only, 422 elsewhere — the worker preflights it too — and the gallery `images.reference_images` JSON column records the COPIED names, per-reference like `source_image`, diffusers-ui-2xi.5). `BaseCapabilities.negative_prompt` (served as `capabilities.negativePrompt`, false only on `flux2_klein` since its `__call__` has no such kwarg — diffusers-ui-2xi.3) gates the raw-string path: the worker OMITS the kwarg, rewrites a typed negative to `""` on the items so gallery metadata describes the render (the null_conditioning rule), and the UI hides the box. LoRAs are supported (diffusers-ui-pg6) via the route in `BaseSpec.lora_target`: krea2/zimage use the pipeline mixin (diffusers auto-converts ComfyUI/AI-Toolkit/kohya key layouts); openmoss has no pipeline-level LoRA API, so the worker injects PEFT adapters on `pipeline.transformer` (`load_lora_adapter`, resolved `transformer.`/`diffusion_model.`/bare key prefix, model-level `set_adapters(weights=...)`/`unload_lora`).
- **Sampler family is declared per base too** (diffusers-ui-43e): `BaseSpec.sampler_family` (`"epsilon"` for sd-1/sd-2/sdxl, `"flow"` for sana/krea2/openmoss/zimage/flux2_klein) selects the tuple `EPSILON_SAMPLERS` / `FLOW_MATCH_SAMPLERS` in the same module — the ONLY place sampler legality is decided. `samplers_for_base()` / `default_sampler_for_base()` / `sampler_conflict_error()` are the three readers: `spec_to_public_dict()` serves the list as `allowed_samplers` (index 0 = default) for `frontend/bases.js` (`samplersForBase()` / `defaultSamplerForBase()`, which `app.js` uses for `samplerOptions()`, `_coerceSamplerToBase()` on model switch / restore / adopt), `enqueue_batch` resolves an omitted `sampler` through it, and `_run_batch` re-checks it pre-load. Legality is *enforced* only for `scheduler_swap: True` bases — swap-less bases ignore the sampler, so a foreign name there is inert, not fatal (that's the `test_openmoss_api.py` contract). **CFG legality** works the same declarative way (diffusers-ui-zqz): `VariantDefault.cfg_locked` marks a guidance-distilled variant row (zimage/krea2 `turbo`) whose `cfg` is the ONLY legal value, not just the default; `cfg_constraint_for()` / `cfg_conflict_error()` sit beside the sampler readers, `enqueue_batch` 422s a mismatch (variant-keyed — non-distilled checkpoints on the same base stay CFG-free), and `cfgLockForModel()` in `frontend/bases.js` disables the Generate-panel CFG input with `_coerceCfgToModel()` snapping it on model switch / restore / adopt. The lock label is value-aware too (diffusers-ui-2xi.6): `cfgLockLabelFor(base, name)` renders the per-model checkbox as "No CFG (0)" only when the locked value is 0 and "CFG locked (1)" for non-zero rows (distilled Klein -4b/-9b), and `defaultCfgLockedForName(name, source, base)` seeds the registration checkbox from the matching locked row, not just the "turbo" name regex. `worker.py` derives its `_FLOW_MATCH_SAMPLERS` from the bases tuple and asserts at import that every declared name exists in `SAMPLER_MAP`; never re-hardcode a sampler list in `frontend/app.js`.
- `_apply_scheduler` **raises** (it used to log a warning and carry on) — a scheduler that can't be built from the serialized config must not run. `_run_batch` turns that, and every other pre-inference rejection, into `_fail_batch(batch, message)`: mark_failed + `queue_item_failed` + one `logger.error`. A raise that escapes `_run_batch` instead would leave the dequeued items stuck in `pending` in the DB.
- `enqueue_batch`'s `batch.board_id` is **optional** (matching `ImageGenerationParams.board_id: str | None`): `null`/absent → the worker records into `PipelineWorker._default_board_id` (the "Default" gallery, wired in `main.py`'s lifespan). The legacy graph parser must keep absent values `None` — `str(None)` used to enqueue the literal board id `"None"`.
- SANA's trained CFG null is **not** Gemma's `""` — during training, `CaptionEmbedder.token_drop` swaps dropped caption rows for the transformer's `y_embedding` buffer ([300, 2304] in text-encoder space, pre `caption_projection`). The diffusers conversion drops that buffer (`convert_sana_to_diffusers.py` pops it), so it must be recovered from the official raw `.pth` into a safetensors sidecar (key `y_embedding`). Convention (diffusers-ui-vus): file in `settings.sana_null_embeds_dir` named after the model source basename (`_diffusers` suffix ignored); `_load_sana_pipeline` validates `caption_channels` and attaches `pipeline._sana_null_embed`; `build_sana_prompt_embeds` → `apply_sana_trained_null` replaces the negative rows of **blank-negative** items with the null prefix and copies their *positive* attention-mask rows (training semantics). The source is a **per-generation choice** (diffusers-ui-gs7): `ImageGenerationParams.null_conditioning` is `"trained"` (y_embedding, the default) or `"empty"` (Gemma's `""`), applied row-by-row so a mixed batch still shares one pipeline call; the switch reaches the encoder as the `use_trained_null` flag list. The capability row `BaseCapabilities.trained_null` (sana only, served as `capabilities.trainedNull`) is what makes the Generate panel show the control — never branch on `base === 'sana'`. The trained null only exists in precomputed embeddings, so it is applied by BOTH sana encoders: `build_sana_prompt_embeds` (Compel on) and `build_sana_prompt_embeds_native` (Compel off — calls `pipeline.encode_prompt` with `__call__`'s own arguments, so prompt semantics are unchanged, then overrides the rows). It is deliberately **not** coupled to `use_compel`. When no sidecar is attached the worker rewrites the item's `null_conditioning` to `"empty"` so gallery metadata describes the render rather than the request. Recovered sidecars for SANA1.5 live on the GPU host under `/root/diffusers-ui/sana_null_embeds/`.
  - **Provisioning a sidecar is automatic** (`backend/model_registry/null_embed.py`, diffusers-ui-0p6): `GET/POST /api/v2/models/sana-null-embed` + a Models-tab card offer it whenever a SANA model lacks one. Tiers, cheapest first — a `.pth` already in the HF cache/local dir (**no network**), else **HTTP range reads** of the remote `.pth` (zip central dir + `data.pkl` + the one storage member ≈3 MB instead of ≈6.4 GB; validated byte-identical to the hand-made sidecar), else a full `allow_download` fetch that is deleted after extraction, else `copy_from` an existing sidecar (merges/composed). The probe is network-free by design (`expected_caption_channels(..., allow_remote=False)`; only `install` may read the small remote `transformer/config.json`, which is also the reshape width). Naming rules live in that ONE module — `loader._attach_sana_null_embed` calls `null_embed.sidecar_candidates()`.
- `CriticalParams` dataclass controls batch grouping — items with different `model_key`, `width`/`height`, `init_image`, etc. go to separate pipeline calls.
- The `_cancel_event` is cleared at the start of each `_run_batch()` so new generations aren't pre-cancelled.

## App lifecycle (startup / shutdown)

Module-level singletons created at import (`backend/main.py`):
`queue_store`, `queue_manager`, `model_registry`, `pipeline_loader`, `broadcaster`, `worker`.

Lifespan startup sequence:
1. Create `images/` and `images/thumbs/` directories
2. `init_db()` — `Base.metadata.create_all` + inline schema migrations
3. Clean orphaned image files not referenced by any `ImageRecord`
4. Ensure "Default" gallery exists; record its `board_id`
5. Ensure "Image To Image Sources" board exists (for img2img source preservation)
6. Restore queue from DB — reset "processing" items to "pending", repopulate deque
7. Load persisted `probe_batch_size` / `max_batch_size_override`
8. Initialize submission serial counter from max `request_serial_number` in DB
9. Start worker as `asyncio.create_task(worker.run())`

Graceful shutdown: `worker.stop()` → wait up to 10 min for idle (`worker.wait_idle()`) → cancel task.

## Model loading / unloading

`PipelineLoader` (`backend/model_registry/loader.py`) holds **one model at a time** (`_loaded_key`).
Load is a no-op if already loaded; otherwise unload first.

Unload sequence (4 steps for max VRAM recovery):
1. Strip accelerate `device_map` hooks
2. Move every sub-module to CPU (releases CUDA allocs)
3. Delete pipeline object + `gc.collect()`
4. `torch.cuda.synchronize()` → `torch.cuda.empty_cache()`

SD1/SDXL loading: `DiffusionPipeline.from_pretrained()` with xformers > SDPA/Flash > standard attention.
SANA loading: float32 base, then bfloat16 cast for text_encoder + transformer. Supports int8/int4 via BitsAndBytes with `device_map="balanced"`.

Modern bases (`loader_kind="modern"` — krea2, openmoss, zimage, future FLUX/SD3.5) all load through ONE generic `_load_modern_pipeline()`, driven entirely by their `BaseSpec` loader fields: `dtype` (string or per-module dict), quantization (CUDA-only; the VAE is never quantized) — int8 via TorchAO int8wo using a granular `PipelineQuantizationConfig(quant_mapping=...)` of per-library-native `TorchAoConfig(Int8WeightOnlyConfig())` instances (diffusers' class for `transformer*`, transformers' for `text_encoder*`), placement via post-load `pipeline.to()` and NO device_map — except on low-host-RAM hosts, where it instead passes the device-type map `device_map="cuda"` so components materialize shard-by-shard on the GPU already quantized (host peak ~one shard instead of ~full bf16 weights; `_use_low_ram_int8_device_map()`, gated by `settings.low_ram_int8_load` = `auto`/`on`/`off`, env `DIFFUSERS_UI_LOW_RAM_INT8_LOAD`; torchao-only — bnb crashes on meta dispatch; diffusers-ui-jnh), int4 via bitsandbytes NF4 with `device_map="balanced"` — optional `custom_pipeline` remote-code module, and `reinit_scheduler` (rebuild the scheduler from its config after load to strip serialized state).
- **Krea 2** (`Krea2Pipeline`): bf16; both repos (`krea/Krea-2-Raw`, `krea/Krea-2-Turbo`) are gated by the Krea Community License — the user needs an HF token (`hf_api_key`) and must have accepted the license. `FlowMatchEulerDiscreteScheduler` with dynamic shifting — `_apply_scheduler` must never replace it. Pass UI `cfg` through unchanged (Krea 2's velocity convention means `gs=0` disables the negative branch).
- **MOSS-Image** (`openmoss`): not a native diffusers pipeline — loads with `DiffusionPipeline.from_pretrained(..., custom_pipeline="pipeline_moss_image", trust_remote_code=True)`. Mixed dtype must stay as shipped: bf16 DiT + LLM text encoder, **fp32 VAE**. `reinit_scheduler=True` and `default_vae_tiling=True`. CUDA-required (its load-error hint points at version/repo-access checks).
- **FLUX.2 Klein** (`flux2_klein`, diffusers-ui-2xi): native `Flux2KleinPipeline` (diffusers ≥0.43) on the generic modern loader — bf16 DiT + Qwen3 encoder + FLUX.2 VAE (f8, 32-ch latents 2×2-patchified into 128-ch **packed token sequences** `(B, S, 128)` during sampling — `preview.py` reshapes them back WITHOUT position ids, since `_pack_latents` is a plain row-major flatten). Its `__call__` has **no `strength`** (reference-edit img2img, diffusers-ui-2xi.2) and **no `negative_prompt` kwarg** — the uncond branch is hardcoded to `""` (diffusers-ui-2xi.3). Distilled `-4b`/`-9b` variants carry `VariantDefault(..., cfg=1.0, cfg_locked=True)` (the non-zero lock is diffusers-ui-2xi.6); the `*-base-*` line stays 50 steps / CFG 4.0, unlocked.
- **Pre-quantized MLX-affine repos** (`BaseSpec.prequant_affine`, diffusers-ui-r5y): community checkpoints such as `mzbac/Z-Image-Turbo-8bit` are NOT diffusers snapshots — `transformer/` ships `model-0000N-of-0000M.safetensors` with no `diffusion_pytorch_model.safetensors[.index.json]` (diffusers then complains about the `.bin` name), every quantized Linear is a U32-packed little-endian uint8 triple (`<name>.weight` U32 `[out, in/4]` + `<name>.scales` + `<name>.biases` F32 `[out, in/32]`, **unsigned** asymmetric codes; dequant is `q*scale + bias`), and the repo's `model_index.json` `_class_name` is wrong (`QwenImagePipeline`). `_load_modern_pipeline` therefore probes the root `quantization.json` for `mode == "affine"` (only for bases with the row — no probe cost elsewhere) and `_load_prequant_affine_pipeline` assembles the pipeline by hand: transformer meta-built from `transformer/config.json`'s own `_class_name` then filled by `mlx_affine.load_prequant_safetensors_dir` with `load_state_dict(strict=True, assign=True)`, vae/scheduler/tokenizer from their subfolders (those ARE valid), and the **text encoder from `PrequantAffine.te_fallback`** (`transformers` has no affine ingest hook). `int8` = `torchao.quantize_(Int8WeightOnlyConfig())` on the CPU-resident dense module; `int4` is refused by name (bnb cannot take a dequantized module). Costs: the dense bf16 transformer exists on CPU first, and the fallback encoder is dense too for a moment — **20.5 GiB host RSS** end to end on int8 (`_PREQUANT_HOST_RAM_GIB` warns below that), so this saves the ~33 GB download and the quantize-on-load pass, not VRAM (10.6 GiB reserved on a 16 GB card at int8, verified by a real render). A base without the row that hits this layout gets `_AFFINE_WEIGHT_HINT` appended to its load failure. Ported from EveryDream2trainer (`model/mlx_affine.py`, `doc/PREQUANT_MLX_AFFINE.md`).

`ModelRegistry` (`backend/model_registry/registry.py`): reads/writes `models.json` keyed by UUID. Each `ModelEntry` has: key (UUID), name, base (an id from `BASE_SPECS` — validated at registration, not a hardcoded Literal), source, source_type, optional hf_api_key, optional quantization, optional `transformer_override` (composed models — see "Composed model add flow"), optional `kind` (default `"model"`; scan candidates use `"lora"`).

**On-disk precision is detected, not remembered** (`backend/model_registry/precision.py`, diffusers-ui-qt8). Measured on diffusers 0.43: passing a `quantization_config` to a checkpoint that already declares one in its component `config.json` **does not raise** — the request is dropped and the params stay `Int8Tensor`; `dtype=bfloat16` does not expand it either (diffusers' cast skips tensor subclasses). So a Quantization choice on such a model is a lie that would flow into gallery metadata and VRAM expectations. `detect_precision()` reads `quantization_config.quant_method`/`quant_type` per probed component (`transformer`, `unet`, `text_encoder*`; never `vae`, which the loaders do not quantize) and otherwise the **safetensors header dtype** of the first shard, is **disk-only** (`snapshot_download(local_files_only=True)`; never a download — an undeterminable source returns `None` and the UI keeps the editable select), and is surfaced in `_entry_to_dict` as `precision` / `precision_locked` / `precision_components`. `Precision.quantized` is True only for a *diffusers-serialized* quantizer: that is the state which cannot be changed in either direction (up = information gone, down = bnb/torchao need a dense module), so `quant_request_conflict()` refuses it in `PipelineLoader.load` before dispatch and the Models page swaps the select for a read-only `.quant-chip` labelled with the value itself. MLX-affine repos are reported (`INT8 (MLX-affine)`) but **not** locked — that loader dequantizes them, so int8-vs-none is still a real choice. `PATCH /api/v2/models/{key}` blocks any quantization *set* on a locked entry (400) while still allowing `""` to clear it; install is not guarded (a repo id is usually not on disk yet). The API and scan endpoints are the only readers — nothing is persisted in `models.json`, so a re-downloaded repo cannot leave a stale claim behind.

### Model discovery / scanning (`backend/model_registry/scanner.py`)

Pipeline detection rules (`_CLASS_NAME_BASES`, `_PIPELINE_FILE_SIGNATURES`, `_guess_base_from_name` patterns) are **projected from `BASE_SPECS`** — declared per base as `class_names` / `file_signatures` / `name_patterns`, matched in specificity order (file > class > name; `sd-1` is the fallback). New bases need no scanner edits.

`scan_local_dir()` walks **recursively** with `os.walk` and finds two marker types:
- **Pipelines** — a directory containing `model_index.json` (candidate `kind="model"`)
- **LoRA folders** — a directory containing `pytorch_lora_weights.safetensors` (candidate `kind="lora"`)

After a match, `dirs[:] = []` prunes descent so pipeline submodules (`unet/`, `vae/`, …) are never re-scanned. `detect_lora_base()` guesses base from safetensors key prefixes (`lora_transformer_*` → sana, `lora_te1_`/`lora_te2_` → sdxl, `lora_te_text_model` → sd-1), falling back to `_guess_base_from_name()`.

### LoRA add flow

The Generate-panel LoRA picker only sees loose `.safetensors`/`.pt` files directly in `settings.loras_dir`. `PipelineWorker._load_loras` loads each one under a short stable adapter name (`lora_adapter_{i}`, assigned per sorted batch set — NOT the filename) and sets per-item strengths via `set_adapters`, on the pipeline or transformer route chosen by `BaseSpec.lora_target`. So a LoRA found anywhere else must be **copied into `loras_dir`** to be usable: `POST /api/v1/loras/install` (`{source, name}`) accepts a weight file or a folder containing `pytorch_lora_weights.safetensors`, copies it in as `<name>.safetensors` (idempotent), and returns a `LoRAEntry` whose `base_models` comes from `detect_lora_base()` (key-signature rules now cover sana/krea2/openmoss/zimage layouts; the `GET /loras/` list endpoint still reports empty `base_models`). On the Models page, `kind === 'lora'` candidates route to this endpoint (via `installLoraCandidate()`), hide the quant select, and `isInstalled()` checks against `loraEntries` by name.

**Generate-panel LoRA controls** (diffusers-ui-lx3): the picker is an editable text input (`_loraQuery`) whose suggestions come from a `<datalist>` over `loraEntries` — deliberately native rather than a custom menu, because a positioned popup inside `.panel-scroll` would need the `position: fixed` handling `boardDropdown` exists for. Anything typed must be resolved before it can be enqueued, so `resolveLoraFile()` maps full filename / bare stem / unique substring (case-insensitive) onto a real filename and returns `null` for unknown or ambiguous text; `addLora()` turns a `null` into `_setError()` instead of silently queueing a file the worker cannot find. Strength is written only through `updateLoraStrength(index, value)`, which ignores non-numeric input (a half-typed field) and clamps to the slider's −1…2 so slider, number input and state can never disagree; the strength number box commits on `change` only, so the Cmd+Enter/Cmd+Shift+Enter shortcut calls `_commitFocusedLoraStrength()` first (it `preventDefault`s the keydown, which would otherwise cancel the browser's Enter-commit and silently enqueue the stale weight); `loraStrengthIs(lora, 0|1)` drives the two preset buttons (`.icon-btn.active`) and the muted `.lora-item.is-off` row. JS tests: `frontend/loraControls.test.js` (logic) and `frontend/loraControls.integration.test.js` (real `index.html` block under Alpine).

### Composed model add flow

A fine-tune that changed only the SANA **transformer weights** needs no disk surgery (`cp -al` + hardlink): `POST /api/v2/models/override` (`{name, base_key, transformer_path}`) registers a **composed** `ModelEntry` — the base entry's settings are COPIED onto it (`source`, `source_type`, `hf_api_key`, `vae_tiling`, `use_compel`) plus `transformer_override` = absolute path to the trained `.safetensors` (bare transformer keys or all-`transformer.`-prefixed). `registry.register_override` / `validate_override_base` enforce the merge policy (SANA only, never on a merge entry); `loader.validate_transformer_override` compares the file's key set against the base pipeline's transformer (union across shards) at creation, and `PipelineLoader.load()` calls `loader._apply_transformer_override` after `_load_sana_pipeline` — `load_state_dict(strict=True)` copies the CPU file into the resident module (dtype cast via `param.copy_`, nothing written to disk). Quantization is rejected at creation and via PATCH (a plain fp state dict cannot load into a bnb-quantized module). `_entry_to_dict` adds `transformer_override` + `override_missing` (kept separate from `files_missing`); the Models page renders an **Add Composed expandable section** (`composeOpen`/`composeForm` in `app()`, not a modal) whose "Scan Dir" lists unused candidates via `GET /api/v2/models/safetensors?path=` (`scanner.find_safetensors_files`, excludes files already used as an override); composed rows show badges and the merge UI is unchanged. LoRAs, img2img, preview and the trained-null sidecar lookup all work unchanged because they only ever see the loaded pipeline keyed by the entry UUID.

## Gallery system

Three tables in `backend/gallery/models.py`:
- **`galleries`**: `id`, `board_id` (UUID, unique), `name`, `created_at`
- **`images`**: `id`, `image_name` (UUID.jpg — or legacy UUID.png, unique), `gallery_id` (FK, nullable), all generation metadata (prompt, negative_prompt, seed, width, height, steps, cfg, cfg_rescale_multiplier, sampler, prediction_type, model_key, model_name), `request_serial_number`, img2img metadata (source_image, source_width, source_height, strength, crop_*), `starred`, `created_at`
- **`tags`** + **`image_tags`** (many-to-many)

`GalleryService` (`backend/gallery/service.py`):
- `list_images()`: paginated, searchable (prompt/negative_prompt), sortable (`request_serial_number`/`created_at`), starred-first, starred-only filter
- `record_image()`: persists generated image; if img2img, copies source into the img2img source board
- `move_images()`: moves images between boards
- `_delete_image_files()`: removes from both `images/` and `images/thumbs/`

Image file paths: `settings.images_dir / image_name` (full), `settings.thumbnails_dir / image_name` (256×256). Save format is `settings.image_format` (`"jpg"` default, `"png"` reverts) with `settings.jpeg_quality` (default 95); mixed `.png`/`.jpg` records coexist — serving derives the MIME type from the file extension.

Schema migrations: inline in `backend/gallery/db.py:_apply_inline_migrations()` (checks for missing columns, adds via `ALTER TABLE`). Alembic setup exists but is unused for main tables.

## Frontend architecture

Single HTML file (`frontend/index.html`) with Alpine.js loaded from `frontend/vendor/`. No build step.

### Tab views
| Tab | Description |
|---|---|
| **Generate** | Three-panel: left controls, center image display, right gallery. Prompt, negative prompt, model, seed, aspect ratio, steps, CFG, sampler, prediction type, batch count, img2img |
| **Queue** | Full-page queue list with status, actions (move front, cancel, resubmit), worker controls (pause, batch size, unload, prune), VRAM stats, ETA |
| **Errors** | Scrollable error log with timestamps |
| **Models** | HuggingFace install, scan HF cache / local dir (finds pipelines **and** LoRA folders recursively), installed models with rename/delete/quantization |

### Cross-component events
`app()` and `gallery()` communicate exclusively via `CustomEvent`:
- `select-image`, `board-changed`, `galleries-updated`, `gallery-first-image-changed` (gallery → app)
- `set-source-image`, `image-star-updated`, `request-models-list` (gallery → app)
- `receive-models-list` (app → gallery)
- `ws-gallery-event`, `ws-reconnected` (preview.js → both)

### Display priority (center panel)
1. Active generation + preview frame (live from WebSocket)
2. Selected image from gallery
3. Gallery's first image
4. Blank placeholder

### WebSocket flow (`frontend/preview.js`)
Connects to `ws://host/ws/preview`. Sends `ping` every 20s.
- `type: "preview"` — Base64 JPEG latent frames, coalesced via `requestAnimationFrame`
- `type: "event"` — Domain events dispatched as `ws-gallery-event` DOM events
Auto-reconnects on close with 2s delay. On reconnect dispatches `ws-reconnected`.

### Prompt brace expansion
InvokeAI-style `{a|b|c}` syntax produces cartesian product; each variant enqueued separately.

## Queue system

`QueueManager` (`backend/queue/manager.py`): in-memory `deque[QueueItem]` with `asyncio.Lock` + `_new_item_event` (asyncio.Event) for worker notification. Ordering is driven solely by `priority_value` (descending; FIFO within a rank) — there is no prepend/run-now boolean. Batches never mix priority levels. `move_to_front` bumps the item's rank to max+1.
- `next_pending_batch_window()`: waits for items, optional collection window
- `dequeue_matching()`: scans entire queue for items matching a predicate (batch grouping)

`QueueStore` (`backend/queue/store.py`): SQLAlchemy async persistence to `queue_items` table. `upsert()`, `reset_interrupted()`, `load_all()`.

### API endpoints (queue)
| Method | Path | Purpose |
|---|---|---|
| `POST /api/v1/queue/default/enqueue_batch` | Primary generation endpoint |
| `GET /api/v1/queue/default/` | List all items |
| `DELETE /api/v1/queue/default/i/{item_id}` | Cancel pending |
| `PUT /api/v1/queue/default/cancel_current` | Cancel in-flight |
| `PUT /api/v1/queue/default/clear` | Cancel all pending |
| `PUT /api/v1/queue/default/prune` | Remove terminal items |
| `PUT /api/v1/queue/default/pause` | Pause worker |
| `PUT /api/v1/queue/default/resume` | Resume worker |
| `PUT /api/v1/queue/default/max_batch_size` | Set batch size cap |
| `POST /api/v1/queue/default/i/{item_id}/resubmit` | Clone and re-enqueue |
| `PUT /api/v1/queue/default/i/{item_id}/move_front` | Move to front |
| `GET /api/v1/queue/default/status` | Worker status (paused, batch size, VRAM, images/sec) |

### Board / gallery API (`/api/v1/boards`)
| `GET /` | List all galleries with image counts |
| `POST /` | Create gallery |
| `PATCH /{board_id}` | Rename gallery |
| `DELETE /{board_id}` | Delete gallery (optionally with images) |

### Image API (`/api/v1/images`)
| `GET /` | Paginated image list with search/sort |
| `GET /i/{name}/full` | Serve raw PNG |
| `GET /i/{name}/thumbnail` | Serve 256×256 thumbnail |
| `GET /i/{name}/metadata` | Generation metadata |
| `DELETE /i/{name}` | Delete image |
| `PATCH /i/{name}/star` | Toggle star |
| `POST /move` | Move images between boards |
| `POST /upload-source` | Upload img2img source |

## Preview system (`backend/pipeline/preview.py`)

Three methods:
1. **TAESD** (higher quality) — Tiny autoencoder from `taesd/` submodule. Variants: `sd1`, `sdxl`, `sana`. Lazy-loaded, thread-safe.
2. **Approx** (fallback, faster) — Linear RGB projection from latent space using fixed color factor matrices.
3. **VAE decode** (`preview_variant="vae"` — generic fallback for 16-ch flow-match spaces without a tiny decoder) — the worker temporarily wraps `scheduler.step` to stash the denoised estimate `x̂₀` (`scheduler._last_pred_original_sample`, read via `USE_PRED_ORIGINAL_SAMPLE`), and preview.py decodes it with the pipeline's own resident VAE (inverting the pipeline's exact final-decode normalization: scalar `scaling_factor`/`shift_factor`, per-channel batch-norm, or `latents_mean`/`latents_std`).
4. **TAE-family tiny decoders** (`preview_variant="taef1"`/`"taef2"`/`"taew21"` for zimage/openmoss+flux2_klein/krea2 — diffusers-ui-j2a) — pre-built MIT weights vendored in `taesd/` (madebyollin); the heavy `taew2_1` decoder class is ported in `backend/pipeline/taehv_decoder.py`. CRITICAL convention: tiny decoders consume the **raw diffusion latents** (no normalization inversion — their configs ship `scaling_factor=1.0`; applying the real VAE's inversion yields dark/oversaturated frames). Structural conversion only: openmoss's 2×2-patchified `(B,128,h,w)` unpatchifies to `(B,32,2h,2w)`, krea2's packed `(B,S,64)` unpacks via `pipeline._unpack_latents` (needs the snapped output dims, passed by the worker), flux2_klein's packed `(B,S,128)` reshapes back through preview.py's own `_flux2_unpack_packed` — no position ids needed since `_pack_latents` is a row-major flatten; the grid mirrors `prepare_latents` from the snapped dims (diffusers-ui-2xi.4) — and taew21 frames are capped at 512px long edge by downscaling the latent grid. Same x̂₀ stash as (3); any tiny-decoder failure falls back to the full-VAE path, then to a placeholder. For `step_callback=False` bases (openmoss) the frames are emitted from the combined cancel+x̂₀ scheduler wrapper (exactly ONE wrapper — never chain two).

`PreviewBroadcaster` maintains WebSocket connection set. Frames are **dropped** for slow consumers; domain events are **never** dropped.


<!-- BEGIN BEADS INTEGRATION v:1 profile:full hash:bacef91e -->
## Issue Tracking with bd (beads)

**IMPORTANT**: This project uses **bd (beads)** for ALL issue tracking. Do NOT use markdown TODOs, task lists, or other tracking methods.

### Why bd?

- Dependency-aware: Track blockers and relationships between issues
- Git-friendly: Dolt-powered version control with native sync
- Agent-optimized: JSON output, ready work detection, discovered-from links
- Prevents duplicate tracking systems and confusion

### Quick Start

**Check for ready work:**

```bash
bd ready --json
```

**Create new issues:**

```bash
bd create "Issue title" --description="Detailed context" -t bug|feature|task -p 0-4 --json
bd create "Issue title" --description="What this issue is about" -p 1 --deps discovered-from:bd-123 --json
```

**Claim and update:**

```bash
bd update <id> --claim --json
bd update bd-42 --priority 1 --json
```

**Complete work:**

```bash
bd close bd-42 --reason "Completed" --json
```

### Issue Types

- `bug` - Something broken
- `feature` - New functionality
- `task` - Work item (tests, docs, refactoring)
- `epic` - Large feature with subtasks
- `chore` - Maintenance (dependencies, tooling)

### Priorities

- `0` - Critical (security, data loss, broken builds)
- `1` - High (major features, important bugs)
- `2` - Medium (default, nice-to-have)
- `3` - Low (polish, optimization)
- `4` - Backlog (future ideas)

### Workflow for AI Agents

1. **Check ready work**: `bd ready` shows unblocked issues
2. **Claim your task atomically**: `bd update <id> --claim`
3. **Work on it**: Implement, test, document
4. **Discover new work?** Create linked issue:
   - `bd create "Found bug" --description="Details about what was found" -p 1 --deps discovered-from:<parent-id>`
5. **Complete**: `bd close <id> --reason "Done"`

### Quality
- Use `--acceptance` and `--design` fields when creating issues
- Use `--validate` to check description completeness

### Lifecycle
- `bd defer <id>` / `bd supersede <id>` for issue management
- `bd stale` / `bd orphans` / `bd lint` for hygiene
- `bd human <id>` to flag for human decisions
- `bd formula list` / `bd mol pour <name>` for structured workflows

### Sync

bd stores issue history in Dolt:

- Each write auto-commits to Dolt history
- Use `bd dolt push`/`bd dolt pull` for remote sync
- Do not treat `.beads/issues.jsonl` as the sync protocol

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

### Important Rules

- ✅ Use bd for ALL task tracking
- ✅ Always use `--json` flag for programmatic use
- ✅ Link discovered work with `discovered-from` dependencies
- ✅ Check `bd ready` before asking "what should I work on?"
- ❌ Do NOT create markdown TODO lists
- ❌ Do NOT use external issue trackers
- ❌ Do NOT duplicate tracking systems

For more details, see README.md and https://github.com/gastownhall/beads/blob/main/docs/getting-started/quickstart.md.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.

<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
