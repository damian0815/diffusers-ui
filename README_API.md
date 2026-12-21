# diffusers-ui API Reference

Base URL: `/api/v1`

- [Galleries (Boards)](#galleries-boards)
- [Images](#images)
- [Queue](#queue)
- [Models](#models)
- [WebSocket](#websocket)

---

## Galleries (Boards)

Prefix: `/api/v1/boards`

### `GET /`

List all galleries (boards).

**Response**
```json
[
  {
    "board_id": "uuid-string",
    "board_name": "My Gallery",
    "created_at": "2025-01-15 10:30:00.123456",
    "image_count": 42
  }
]
```
`image_count` is only present when returned from the list endpoint.

Galleries also store a nullable `last_image_name` column — the implicit "last
viewed" bookmark maintained by the Images endpoints below; it is not part of
the boards response.

### `POST /?board_name=My+Gallery`

Create a new gallery.

**Query** `board_name` (str, required)

**Response**
```json
{
  "board_id": "uuid-string",
  "board_name": "My Gallery",
  "created_at": "2025-01-15 10:30:00.123456"
}
```

### `PATCH /{board_id}?board_name=New+Name`

Rename a gallery.

**Path** `board_id` — UUID of the gallery  
**Query** `board_name` (str, required)

**Response** Same as `POST /`.

### `DELETE /{board_id}?include_images=false`

Delete a gallery.

**Path** `board_id`  
**Query** `include_images` (bool, default `false`) — also delete all images in the gallery

**Response**
```json
{ "deleted": "board-id", "deleted_images": ["img1.png", "img2.png"] }
```

---

## Images

Prefix: `/api/v1/images`

### `GET /`

Paginated list of images in a gallery. Ordered by `request_serial_number DESC NULLS LAST, created_at DESC`.

**Query**
| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `board_id` | str | required | gallery UUID |
| `search` | str | — | full-text search on prompt/negative_prompt |
| `sort_by` | str | `request_serial_number` | `request_serial_number` (submission order) or `created_at` (generation order) |
| `sort_dir` | str | `desc` | `asc` or `desc` |
| `starred_first` | bool | `false` | promote starred images to the top of the sort |
| `starred_only` | bool | `false` | only starred images (legacy filter) |
| `offset` | int | `0` | pagination offset |
| `limit` | int | `50` | page size |

**Response**
```json
{
  "total": 200,
  "offset": 0,
  "limit": 50,
  "items": [ /* image record dicts */ ]
}
```

### `GET /names?board_id=uuid`

Return all image names in a gallery (unpaginated).

**Response**
```json
{ "image_names": ["abc.png", "def.png"] }
```

### `GET /comparison_models`

Candidate model list for gallery compare mode: registered models (from
`models.json`, in insertion order = added order, LoRA entries excluded)
followed by removed models that still have images in the DB (ordered by most
recent image). Never-used registered models are still listed (`image_count: 0`).

**Response**
```json
{
  "models": [
    { "model_key": "uuid", "model_name": "Model A", "registered": true, "image_count": 12, "last_used": "2026-11-10 09:12:03.123456" },
    { "model_key": "uuid", "model_name": "Ghost Model", "registered": false, "image_count": 1, "last_used": "2026-11-08 22:01:44.500000" }
  ]
}
```

### `GET /compare`

All images from any board whose identity hash equals the reference image's.
Identity = SHA-256 of the canonical JSON of the selected `fields` (names:
`prompt`, `negative_prompt`, `seed`, `width`, `height`, `cfg`, `model` — `model`
maps to the stable `model_key`). Ordered by `request_serial_number DESC NULLS LAST`,
paginated. Response mirrors `GET /` so the frontend grid is shared, plus
`comparison_hash`/`fields`; items additionally carry `board_id`/`board_name`.

**Query**
| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `reference` | str | required | `image_name` of the displayed image |
| `fields` | repeated str | all except `model` | canonical field names to match on; empty set allowed |
| `models` | repeated str | `[]` | model_keys to restrict to; empty ⇒ no model restriction |
| `offset` | int | `0` | pagination offset |
| `limit` | int | `50` | page size |

**Response**
```json
{
  "total": 3, "offset": 0, "limit": 50,
  "items": [ /* image record dicts + board_id/board_name */ ],
  "comparison_hash": "e3b0c4...",
  "fields": ["prompt", "negative_prompt", "seed", "width", "height", "cfg"]
}
```

Errors: `400` on unknown `fields` names (lists the offenders); `404` if `reference`
does not exist.

### `POST /move`

Move images between galleries.

**Body**
```json
{
  "image_names": ["img1.png", "img2.png"],
  "source_board_id": "uuid",
  "target_board_id": "uuid"
}
```

**Response**
```json
{ "moved": 2, "target_board_id": "uuid" }
```

### `GET /i/{image_name}/full`

Serve the full-resolution PNG image file.

### `GET /i/{image_name}/thumbnail`

Serve the thumbnail PNG. Falls back to the full image if the thumbnail doesn't exist.

### `GET /i/{image_name}/metadata`

Return generation metadata for an image.

**Response**
```json
{
  "image_name": "abc123.png",
  "prompt": "a cat",
  "negative_prompt": "",
  "seed": 12345,
  "width": 512,
  "height": 512,
  "steps": 20,
  "cfg": 7.5,
  "cfg_scale": 7.5,
  "cfg_rescale_multiplier": 0.0,
  "sampler": "dpmpp_2m",
  "scheduler": "dpmpp_2m",
  "prediction_type": "default",
  "null_conditioning": "trained",
  "nag_scale": null,
  "nag_tau": null,
  "nag_alpha": null,
  "model_key": "model-key",
  "model_name": "Model Name",
  "starred": false,
  "bookmarked": false,
  "request_serial_number": 42,
  "created_at": "2025-01-15 10:30:00.123456",
  "tags": ["tag1", "tag2"],
  "source_image": null,
  "source_width": null,
  "source_height": null,
  "strength": 0.75,
  "crop_left": 0,
  "crop_top": 0,
  "crop_width": 0,
  "crop_height": 0
}
```

### `GET /i/{image_name}/gallery`

Return the gallery (board) that contains this image.

**Response**
```json
{ "board_id": "uuid", "board_name": "My Gallery" }
```

Both fields are `null` if the image is orphaned.

### `DELETE /i/{image_name}`

Delete an image (record + file + thumbnail).

**Response**
```json
{ "deleted": "abc123.png" }
```

### `PATCH /i/{image_name}/star?starred=true`

Set the starred flag on an image.

**Query** `starred` (bool, required)

**Response** Full image record dict.

### `PATCH /i/{image_name}/bookmark?bookmarked=true`

Set the explicit bookmark flag (`images.bookmarked`) on an image. `bookmarked`
is independent of `starred`: starred means "high quality", bookmarked means
"come back to this".

**Query** `bookmarked` (bool, required)

**Response** Full image record dict. No WebSocket broadcast (same precedent as
`/star`) — the local UI updates itself; cross-tab staleness is acceptable.

### `GET /bookmarks?board_id=uuid`

The current board's explicit bookmarks plus its implicit last-viewed image.

**Query** `board_id` (str, required) — gallery UUID. `404` when the board does not exist.

**Response**
```json
{
  "last_viewed": { /* image record dict, or null */ },
  "items": [ /* image record dicts, request_serial_number DESC NULLS LAST then created_at DESC */ ]
}
```

`last_viewed` reflects `galleries.last_image_name` and is `null` when unset, or
when the pointed-to image was deleted or moved to another board. The
last-viewed image may also be explicitly bookmarked; it is then returned in
**both** `last_viewed` and `items` — clients de-duplicate when building
dropdown rows, which keeps the two concepts independent.

### `PUT /i/{image_name}/last-viewed`

Record the image as the last-viewed image of its board (implicit bookmark).
The board is derived server-side from the image, so a selection made from the
queue viewer records against the image's own board, not whichever board is
open. A newer PUT simply replaces the previous pointer; deleting the image or
moving it to another board clears the old board's pointer.

**Response** Full image record dict plus `"board_id"` (UUID, or `null` when the
image belongs to no board — still `200`). `404` if the image does not exist.
No WebSocket broadcast: navigation state must not yank other tabs around.

### `POST /i/{image_name}/tags/{tag_name}`

Add a tag to an image.

**Response** Full image record dict.

### `DELETE /i/{image_name}/tags/{tag_name}`

Remove a tag from an image.

**Response** Full image record dict.

### `POST /upload-source`

Upload an image file (PNG/JPEG) to use as an img2img source image. Accepts multipart/form-data.

**Body** `file` — image file (multipart upload)

**Response**
```json
{
  "image_name": "abc123.png",
  "width": 1024,
  "height": 768
}
```

---

## Queue

Prefix: `/api/v1/queue/{queue_id}`

`queue_id` is typically `default`.

### `POST /enqueue_batch`

Enqueue one or more generation jobs. Accepts both the native flat format and the legacy InvokeAI graph format (auto-detected by the presence of `batch.graph`).

**Body (native format)**
```json
{
  "batch": {
    "prompt": "a cat",
    "negative_prompt": "",
    "seed": -1,
    "width": 512,
    "height": 512,
    "steps": 20,
    "cfg": 7.5,
    "cfg_rescale_multiplier": 0.0,
    "sampler": "dpmpp_2m",
    "prediction_type": "default",
    "null_conditioning": "trained",
    "nag_scale": 3.0,
    "nag_tau": 2.5,
    "nag_alpha": 0.25,
    "model_key": "model-key",
    "board_id": "uuid",
    "count": 1,
    "init_image": null,
    "strength": 0.75,
    "source_width": null,
    "source_height": null,
    "crop_left": 0,
    "crop_top": 0,
    "crop_width": 0,
    "crop_height": 0,
    "priority": 1
  }
}
```

**`batch` fields**

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `prompt` | str | — | **required**. InvokeAI-style `{a\|b\|c}` groups are expanded client-side only |
| `model_key` | str | — | **required** — key of a registered model |
| `board_id` | str | `null` | target gallery UUID. Omitted/`null` → the worker records the image into its **default board** (the "Default" gallery) |
| `sampler` | str | `null` | one of `SAMPLER_MAP`'s names. Omitted → the model base's default, i.e. `allowed_samplers[0]` from [`GET /bases`](#get-bases) (`euler_flowmatch_dynshift` for SANA and the flow-match bases, `dpmpp_2m` for SD 1.x/2.x/SDXL) |
| `prediction_type` | str | `"default"` | `default` = do not override the scheduler's own |
| `negative_prompt` | str | `""` | ignored (and recorded as empty) on bases whose `capabilities.negativePrompt` is false — `flux2_klein`, whose `__call__` has no negative-prompt kwarg |
| `seed` | int | `-1` | `-1` = independent random seed per item |
| `width` / `height` | int | `512` | snapped to the base's `resolutionStep` |
| `steps` / `cfg` | int / float | `20` / `7.5` | |
| `cfg_rescale_multiplier` | float | `0.0` | ignored on bases whose capability row says `cfgRescale: false` |
| `null_conditioning` | str | `"trained"` | see below |
| `nag_scale` | float | `3.0` | NAG strength; `1.0` = off. Must be `>= 1.0` (else 422). Only used on bases whose capability row says `nag: true` when the run is CFG-free with a non-blank negative |
| `nag_tau` | float | `2.5` | NAG L1-norm clamp (must be `> 0`). Advanced / API-only in v1 |
| `nag_alpha` | float | `0.25` | NAG blend back toward the unguided output (must be `0.0`–`1.0`, else 422). Advanced / API-only in v1 |
| `count` | int | `1` | number of items to create |
| `init_image`, `strength`, `source_width`, `source_height`, `crop_*` | | | img2img; rejected up front on bases with `img2img: false`. On `img2imgImpl: "reference_edit"` (`flux2_klein`) the source is a conditioning **reference** — `strength` is inert and ignored there |
| `reference_images` | list | `[]` | extra conditioning references, ordered after `init_image` (diffusers-ui-2xi.5). Legal only on `img2imgImpl: "reference_edit"` bases and only together with `init_image` — anything else is a 422. Recorded on the gallery row as copied `source_*` filenames in `reference_images` |
| `lora_keys`, `lora_strengths` | list | `[]` | parallel lists |
| `priority` | int | `1` | ordering rank, see below |

**Sampler policy.** A base denoises in one parameterisation only, and the
worker replaces its scheduler for the SD-family bases and SANA
(`schedulerSwap: true`): a sampler from the wrong family builds a scheduler that
fails much later, inside the first denoising step (`prediction_type given as
flow_prediction must be one of \`epsilon\`, or \`v_prediction\``). Such pairs are
therefore refused at submission with **422** and a message naming the samplers
the base does run. Bases that keep their serialized scheduler
(`schedulerSwap: false` — `krea2`, `openmoss`, `zimage`) ignore the field
entirely, so any name is accepted there. The worker repeats the same check before
loading, which covers items restored from the database and resubmissions.

When `count > 1` and `seed >= 0`, successive items auto-increment the seed.  
When `seed == -1`, each item gets an independent random seed.

`null_conditioning` picks what conditions the CFG (uncond) branch when
`negative_prompt` is blank: `"trained"` uses the base's trained CFG null —
SANA's transformer `y_embedding` buffer, recovered from a sidecar in
`settings.sana_null_embeds_dir` (see `GET /api/v2/models/bases` →
`capabilities.trainedNull`) — while `"empty"` uses the text encoder's embedding
of `""`. A non-blank negative is always encoded as typed, so the field is inert
then; bases without a trained null ignore it.

**Normalized Attention Guidance (NAG).** Guidance-distilled bases such as
Z-Image-Turbo bake CFG into their weights and run at `cfg = 0.0` (locked), so
the pipeline never runs a negative/uncond branch and a `negative_prompt` would
otherwise be ignored. On a base whose capability row says `nag: true`
(currently only `zimage`; see `GET /api/v2/models/bases`), the worker restores
negative prompting *inside* the transformer's attention features
(`backend/pipeline/nag.py`) whenever **all** of: `cfg <= 1.0`, a non-blank
`negative_prompt`, and `nag_scale > 1.0`. NAG is norm-bounded, so it runs safely
across every denoising step without collapsing the distilled trajectory.
Compel negative-prompt weights (e.g. `(blue:0.5)`) are honored. Batches are
grouped so an item without NAG never shares a pipeline call with an active-NAG
item, and the completed image records `nag_scale` / `nag_tau` / `nag_alpha`
only when NAG actually drove the render (NULL otherwise — the metadata
describes the render, not an inert request value).

`batch.priority` is an ordering rank: higher numbers render/process earlier
(within equal rank, submission order is kept). Default `1`. There is no
separate "prepend" flag — rank drives all ordering (rank 2 and above run
ahead of default-ranked work; `move_front` bumps a pending item's rank to
max+1). The legacy graph format accepts `batch.priority` the same way.

**Response**
```json
{
  "queue_id": "default",
  "items": [
    {
      "item_id": 1,
      "status": "pending",
      "image_name": null,
      "prompt": "a cat",
      "negative_prompt": "",
      "seed": 12345,
      "width": 512,
      "height": 512,
      "steps": 20,
      "cfg": 7.5,
      "cfg_rescale_multiplier": 0.0,
      "sampler": "dpmpp_2m",
      "prediction_type": "default",
      "null_conditioning": "trained",
      "model_key": "model-key",
      "model_name": "Model Name",
      "board_id": "uuid",
      "init_image": null,
      "strength": 0.75,
      "source_width": null,
      "source_height": null,
      "crop_left": 0,
      "crop_top": 0,
      "crop_width": 0,
      "crop_height": 0,
      "starred": false,
      "request_serial_number": null,
      "created_at": null,
      "tags": []
    }
  ]
}
```

### `GET /`

List all tracked queue items.

**Response**
```json
{
  "queue_id": "default",
  "items": [
    {
      "item_id": 1,
      "status": "pending",
      "output_image_name": null,
      "error": null,
      "prompt": "a cat",
      "model_key": "model-key"
    }
  ]
}
```

Status values: `pending`, `processing`, `completed`, `failed`, `cancelled`.

### `GET /i/{item_id}`

Get a single queue item.

**Response**
```json
{
  "queue_id": "default",
  "item_id": 1,
  "status": "completed",
  "output_image_name": "abc123.png",
  "error": null
}
```

### `DELETE /i/{item_id}`

Cancel a pending queue item.

**Response**
```json
{ "queue_id": "default", "item_id": 1, "cancelled": true }
```

### `PUT /i/{item_id}/move_front`

Move a pending item to the front of the queue by bumping its `priority_value`
to max+1 (above every other tracked item).

**Response**
```json
{ "queue_id": "default", "item_id": 1, "moved": true }
```

Returns 400 if the item is not pending.

### `POST /i/{item_id}/resubmit`

Clone a queue item (any status) and re-enqueue it at the same priority rank.
Use `move_front` afterwards to jump it ahead of the queue.

**Response**
```json
{
  "queue_id": "default",
  "item_id": 42,
  "resubmitted_from": 1
}
```

### `PUT /cancel_current`

Cancel the in-flight generation.

**Response**
```json
{ "queue_id": "default", "cancelled_ids": [1] }
```

### `GET /status`

Return worker status (paused state and max_batch_size setting).

**Response**
```json
{
  "queue_id": "default",
  "paused": false,
  "max_batch_size": 0
}
```

### `PUT /pause`

Pause batch processing after the current generation finishes.

**Response**
```json
{ "queue_id": "default", "paused": true }
```

### `PUT /resume`

Resume batch processing.

**Response**
```json
{ "queue_id": "default", "paused": false }
```

### `PUT /max_batch_size`

Set a user cap on batch size (0 = auto).

**Body**
```json
{ "max_batch_size": 4 }
```

**Response**
```json
{ "queue_id": "default", "max_batch_size": 4 }
```

### `PUT /clear`

Cancel all pending items.

**Response**
```json
{ "queue_id": "default", "cancelled_count": 5 }
```

### `PUT /prune`

Remove completed/failed/cancelled items from the in-memory tracking.

**Response**
```json
{ "queue_id": "default", "pruned_count": 10 }
```

---

## Models

Prefix: `/api/v2/models`

### `GET /`

List all registered models.

**Response**
```json
{
  "models": [
    {
      "key": "model-key",
      "name": "Model Name",
      "type": "sd-1",
      "base": "sd-1",
      "source": "owner/repo-name",
      "source_type": "hf_repo_id",
      "has_api_key": false,
      "quantization": null,
      "vae_tiling": false,
      "use_compel": true,
      "files_missing": false,
      "transformer_override": null,
      "override_missing": false,
      "merge": null,
      "precision": "INT8 (torchao)",
      "precision_locked": true,
      "precision_components": {
        "transformer": "INT8 (torchao)",
        "text_encoder": "INT8 (torchao)"
      }
    }
  ]
}
```

`precision` (diffusers-ui-qt8) describes the weights **as they exist on disk**, read
from each component's `config.json` `quantization_config` (diffusers-native
serialized quantizer) or, failing that, the safetensors header dtype
(`BF16`/`FP16`/`FP32`, or `INT8 (MLX-affine)` for the mzbac-style packing).
`precision_locked: true` means a serialized quantizer fixes the precision — the UI
replaces the Quantization select with a read-only chip. All three keys are
**absent** when the precision cannot be determined (repo not cached yet, no probe
component, unreadable config); `GET /scan_hf_cache` and `GET /scan_local_dir`
return the same fields, which is why they are disk-only and never trigger a
download.

### `GET /bases`

List the declarative model-base registry (`backend/model_registry/bases.py`
`BASE_SPECS`) that drives the frontend: base dropdown options, install hints,
sampling defaults (including name-substring variants like `turbo`), and the
per-base capability flags the UI keys its controls off. `variant_defaults[].
cfg_locked` marks a distilled variant whose `cfg` is not just the default but
the only legal value — `enqueue_batch` rejects anything else with 422, and the
Generate panel disables the CFG input for such models. Adding a base is a
one-entry Python change — no frontend or HTML edits.

**Response**
```json
{
  "bases": [
    {
      "id": "krea2",
      "label": "Krea 2",
      "badge_label": "Krea 2",
      "install_hint": "Krea 2 repos are gated by the Krea Community License: ...",
      "name_patterns": ["krea"],
      "default_steps": 28,
      "default_cfg": 4.5,
      "variant_defaults": [{ "substring": "turbo", "steps": 8, "cfg": 0.0, "cfg_locked": true }],
      "allowed_samplers": ["euler_flowmatch_dynshift", "euler_flowmatch_shift1", "euler_flowmatch_shift8"],
      "capabilities": {
        "resolutionStep": 16, "preview": "taew21", "schedulerSwap": false,
        "stepCallback": true, "compel": false, "cfgRescale": false,
        "img2img": false, "img2imgImpl": null, "loras": true, "merges": false,
        "quantization": true, "trainedNull": false, "nag": false,
        "negativePrompt": true
      }
    }
  ]
}
```
Ordered newest / most-specific first. Loader internals (`loader_kind`,
`dtype`, `custom_pipeline`, …) are deliberately not exposed. `trainedNull`
(true only for `sana`) is what makes the Generate panel offer the per-generation
`null_conditioning` switch. `nag` (true only for `zimage`) is what makes the
panel offer the Negative Prompt + NAG Strength controls at CFG-free settings —
see [`POST /enqueue_batch`](#post-enqueue_batch). `img2imgImpl` is the img2img
**mode** for that base — `null` when `img2img` is false, otherwise `"native"`
(passes `image` + `strength`), `"precomputed_timesteps"` (`sana`) or
`"reference_edit"` (`flux2_klein`, which takes `image` but **no** `strength` —
so the panel hides the Strength slider for it). `negativePrompt` (false only
for `flux2_klein`, whose `__call__` has no such kwarg) tells the panel to hide
the Negative Prompt box; a typed negative is dropped at the worker and
**recorded as empty** so gallery metadata describes the render.
`allowed_samplers` lists the samplers that base can
run, preference-ordered — index 0 is the default the panel selects and that
`enqueue_batch` fills in when `sampler` is omitted (see
[`POST /enqueue_batch`](#post-enqueue_batch)).

### `GET /sana-null-embed`

Trained-CFG-null (`y_embedding`) provisioning state for every registered model
whose base declares `capabilities.trainedNull` (SANA). **Never touches the
network** — it reads the sidecar dir, the local pipeline dir and the HF cache.

**Response**
```json
{
  "items": [
    {
      "model_key": "uuid", "name": "SANA 1.5", "loaded": false,
      "probe": {
        "source": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        "stem": "SANA1.5_1.6B_1024px",
        "path": "sana_null_embeds/SANA1.5_1.6B_1024px.safetensors",
        "exists": false, "size_bytes": null, "provenance": null,
        "caption_channels": null, "cached_pth": null,
        "repos": ["Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
                  "Efficient-Large-Model/SANA1.5_1.6B_1024px"]
      },
      "job": null
    }
  ],
  "sidecars": [{ "stem": "SANA1.5_1.6B_1024px",
                 "file": "SANA1.5_1.6B_1024px.safetensors",
                 "size_bytes": 2765160, "provenance": { "method": "range" } }],
  "dir": "sana_null_embeds"
}
```

### `POST /sana-null-embed`

Starts provisioning the sidecar; returns immediately. Poll
`GET /sana-null-embed` for `job.state` (`running` → `done` | `error`, with
`job.step` progress text).

**Body** (all optional; `model_key` preferred, else `source`)
```json
{ "model_key": "uuid", "copy_from": null, "pth_path": null, "allow_download": false }
```

Tiers, cheapest first (diffusers-ui-0p6):
1. `cache` — a raw `.pth` already on disk (local dir or HF cache): no network.
2. `range` — HTTP **range reads** of just the target storage member of the remote
   `.pth` (zip central directory + `data.pkl` + ~2.7 MB): ≈3 MB instead of ≈6.4 GB.
3. `download` — only with `allow_download: true`: the whole `.pth`, deleted after.
4. `copy` — `copy_from: "<sidecar stem>"` clones an existing sidecar (right for
   merges / composed entries), rejected if `caption_channels` disagrees.

Sidecars are written as `<source basename, _diffusers stripped>.safetensors`
(key `y_embedding`, fp32, `[model_max_length, caption_channels]`) beside a
`<same>.json` provenance record (repo, file, key, member, shape, dtype, sha256).

### `GET /get_by_attrs?name=...&type=...&base=...`

Find a model by attributes (InvokeAI-compatible). Returns 404 if not found.

**Query** `name` (str), `type` (str), `base` (str)

**Response** Single model entry dict.

### `POST /install?source=owner/repo`

Register a new model.

**Query** `source` (str, required) — HuggingFace repo ID or local path

**Body**
```json
{
  "name": "Model Name",
  "base": "sd-1",
  "source_type": "hf_repo_id",
  "hf_api_key": null,
  "quantization": null,
  "vae_tiling": false,
  "use_compel": true
}
```

`source_type`: `hf_repo_id` (default) or `local_path`  
`base`: `sd-1`, `sd-2`, `sdxl`, `sana`, `krea2`, `openmoss`, `zimage` — the
canonical list is the `BaseSpec` registry, served by [`GET /bases`](#get-bases);
unknown values → **400**.  
`quantization`: `int8`, `int4`, or `null` — accepted for every base (any other
string → **400**), but only honored by bases whose `BaseSpec` capability row
sets `quantization: true` (`sana`, `krea2`, `openmoss`, `zimage`); other bases
reject it with **400**. Quantized loading requires a CUDA device.  
`vae_tiling`: enable VAE tiling on load (lower VRAM)  
`use_compel`: encode prompts via Compel (default `true`; honored only for bases
whose `capabilities.compel` is true — `sd-1`, `sd-2`, `sdxl`, `sana`, and since
compel 2.7 / diffusers-ui-xt4, `zimage` via `CompelForZImage`). Weighted syntax
works on all of them; long prompts are chunked for the SD-family bases, while
zimage mirrors the pipeline's own semantics (truncation at 512 tokens).

**Response** Single model entry dict.

### `PATCH /{key}`

Update a model's name, quantization and/or prompt-encoding settings.

**Body** (all fields optional)
```json
{ "name": "New Name", "quantization": "int8", "use_compel": false }
```
Send `"quantization": ""` to clear quantization.  
`use_compel`: `true`/`false` — toggles Compel prompt encoding for the model.

Setting `quantization` on a model whose weights are **already quantized on disk**
(`precision_locked: true`) → **400**, with the detected precision in `detail`.
diffusers drops such a request without warning, so accepting it would leave the
entry claiming a precision the weights do not have; clear it with `""` instead.
Model **loading** enforces the same rule (a contradicting request fails the batch
before any VRAM is spent), while a request that merely matches what is on disk is
allowed through — that keeps entries created before detection working.

**Response** Updated model entry dict.

### `DELETE /{key}`

Remove a model from the registry.

**Response** `{ "deleted": "model-key" }`

### `POST /merge`

Create a **model merge** — a weighted blend of the `transformer` weights of 2+
registered SANA models. Only a *specification* is stored; no merged weight file
is written. The blend is materialised in CPU RAM at inference time when the
merge is loaded.

**Body**
```json
{
  "name": "My SANA Blend",
  "components": [
    { "key": "component-key-1", "weight": 1.0 },
    { "key": "component-key-2", "weight": 2.0 }
  ]
}
```

`weight` defaults to `1.0`. Alphas are normalized over the sum of all weights.

**Validation (definition time)**
- Structural errors (fewer than 2 components, unknown key, non-SANA model,
  nested merge, non-positive weight) → **400** with a plain-string `detail`.
- Architecture mismatch (a component's transformer key set differs from the
  base/first model) → **400** with a structured `detail`:
  ```json
  {
    "detail": {
      "error": "Merge architecture mismatch",
      "components": { "offending-key": "human-readable reason" }
    }
  }
  ```

**Response** A model entry dict with a `merge` field:
```json
"merge": [
  { "key": "component-key-1", "weight": 1.0, "name": "Sana A" }
]
```
`name` is `"(deleted)"` if the component model has been removed from the registry.

Merge models:
- have `quantization` forced to `null` (PATCH to set one → **400**)
- cannot be used as components of another merge
- are listed in `GET /` with a populated `merge` field

### `POST /override`

Register a **composed model**: a registered SANA base model plus a trained
transformer `.safetensors` file. Nothing is copied or linked on disk —
`PipelineLoader.load()` loads the base pipeline normally, then swaps the
trained state dict into `pipeline.transformer` in memory (the degenerate
single-file case of a merge). The base entry's settings (`source`,
`source_type`, `hf_api_key`, `vae_tiling`, `use_compel`) are copied onto the
new entry, so deleting the base afterwards does not break the composed model.

**Body**
```json
{
  "name": "My SANA Fine-tune",
  "base_key": "registered-sana-model-key",
  "transformer_path": "/absolute/path/to/diffusion_pytorch_model.safetensors"
}
```

`transformer_path` may hold bare transformer keys or full pipeline-style
keys (all prefixed with `transformer.` — the prefix is stripped at load).

**Validation (definition time)** → **400** with a plain-string `detail` when:
- `base_key` is unknown, the base is not SANA, or the base is itself a merge
- the file does not exist or is not a `.safetensors`
- the file's (prefix-normalized) key set differs from the base pipeline's
  transformer key set (union across shards)

Composed entries:
- have `quantization` forced to `null` (PATCH to set one → **400**)
- are listed in `GET /` / returned with `transformer_override` (path or null)
  and `override_missing` (`true` when the file has since been moved/deleted)

### `GET /safetensors`

List loose `.safetensors` files under a directory (recursive, newest-first,
hidden/`__pycache__`/`node_modules` dirs pruned, capped at 400 results with a
`truncated` flag) — feeds the Models-page "Add Composed" file picker. Files
already registered as some composed model's `transformer_override` are omitted.

**Query**: `path` — absolute directory. Non-directories → **400**.

**Response**
```json
{
  "path": "/searched/dir",
  "files": [
    { "name": "diffusion_pytorch_model.safetensors",
      "path": "/searched/dir/run/ckpt.safetensors",
      "dir": "/searched/dir/run",
      "size_bytes": 3417284548,
      "mtime": "2026-12-12T13:47:00+00:00",
      "kind": "checkpoint" }
  ],
  "truncated": false
}
```
`kind` is a cheap *filename* heuristic (`pytorch_lora_weights.safetensors` →
`"lora"`, else `"checkpoint"`) for row labeling only — the real architecture
check happens in `POST /override`.

### `GET /loaded`

Return the key of the currently loaded model pipeline.

**Response**
```json
{ "loaded_key": "model-key" }
```

`loaded_key` is `null` when no model is loaded.

### `POST /unload_cache`

Unload the current model from memory/VRAM.

Returns **409 Conflict** if a generation is in progress.

**Response**
```json
{ "unloaded": true }
```

### `GET /scan_hf_cache`

Scan the HuggingFace cache directory for installable models (does not modify the registry).

**Response**
```json
{ "candidates": [ /* model entry dicts */ ] }
```

### `GET /scan_local_dir?path=/path/to/models`

Scan a local directory for installable models (does not modify the registry).

**Query** `path` (str, required)

**Response**
```json
{ "candidates": [ /* model entry dicts */ ] }
```

---

## WebSocket

### `WS /ws/preview`

Live latent preview frames during generation. Frames are produced per
`capabilities.preview` of the active base's row: `"sd1"`/`"sdxl"`/`"sana"`
(TAESD), `"taef1"`/`"taef2"`/`"taew21"` (TAE-family tiny decoders for the
flow-match spaces — zimage/openmoss/krea2, diffusers-ui-j2a; full-VAE
fallback when the tiny decode is unavailable), `"vae"` (full VAE decode of
the x̂₀ estimate), or `null` (no preview frames).

The server pushes JSON messages:
```json
{
  "type": "preview",
  "item_id": 1,
  "image_b64": "<base64-encoded JPEG>",
  "step": 5,
  "total_steps": 20
}
```

Domain events are wrapped with a `type` and `event` field:
```json
{
  "type": "event",
  "event": "queue_item_completed",
  "data": { "item_id": 1, "image_name": "abc123.png" }
}
```

Clients should send periodic `ping` text messages to keep the connection alive.

---

## WebSocket Broadcast Events

The server broadcasts these events via the shared broadcaster (all connected WebSocket clients):

| Event | Detail | When |
|-------|--------|------|
| `queue_item_enqueued` | full image-record dict | new job enqueued |
| `queue_item_completed` | `{item_id, image_name}` | job finished |
| `queue_item_failed` | `{item_id, error}` | job failed |
| `queue_item_cancelled` | `{item_id}` | job cancelled |
| `worker_paused` | `{}` | worker paused after current batch |
| `worker_resumed` | `{}` | worker resumed |
| `image_created` | full image-record dict | image recorded to gallery |
| `image_deleted` | `{image_name, board_id}` | image removed |
| `images_moved` | `{image_names, source_board_id, target_board_id}` | images moved between galleries |
| `board_created` | `{board_id, board_name, created_at}` | new gallery created |
| `board_renamed` | `{board_id, board_name, created_at}` | gallery renamed |
| `board_deleted` | `{board_id}` | gallery deleted |

These events are delivered to all WebSocket clients connected to `/ws/preview` and are also forwarded to the frontend via `ws-gallery-event` DOM events.
