"""Integration tests for /api/v1/queue/* endpoints."""
import pytest
from unittest.mock import AsyncMock

from tests.conftest import make_enqueue_body

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def enqueue_one(client, **overrides) -> dict:
    resp = await client.post(
        "/api/v1/queue/default/enqueue_batch",
        json=make_enqueue_body(**overrides),
    )
    assert resp.status_code == 200
    data = resp.json()
    # Normalise: API returns {"items": [...]}, tests use item_ids
    if "items" in data and "item_ids" not in data:
        data["item_ids"] = [it["item_id"] for it in data["items"]]
    return data


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_returns_item_id(client):
    data = await enqueue_one(client)
    assert "item_ids" in data
    assert len(data["item_ids"]) == 1
    assert isinstance(data["item_ids"][0], int)


@pytest.mark.asyncio
async def test_enqueue_returns_queue_id(client):
    data = await enqueue_one(client)
    assert data["queue_id"] == "default"


@pytest.mark.asyncio
async def test_get_queue_item_status(client):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    resp = await client.get(f"/api/v1/queue/default/i/{item_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("pending", "processing", "completed", "failed")


@pytest.mark.asyncio
async def test_get_nonexistent_item_returns_404(client):
    resp = await client.get("/api/v1/queue/default/i/99999")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_cancel_pending_item(client):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    resp = await client.delete(f"/api/v1/queue/default/i/{item_id}")
    assert resp.status_code == 200
    result = resp.json()
    assert result["item_id"] == item_id


@pytest.mark.asyncio
async def test_clear_queue(client):
    await enqueue_one(client)
    await enqueue_one(client)
    resp = await client.put("/api/v1/queue/default/clear")
    assert resp.status_code == 200
    assert "cancelled_count" in resp.json()


# ---------------------------------------------------------------------------
# WebSocket event broadcasts on queue mutations
# ---------------------------------------------------------------------------

def _last_broadcast(broadcaster, event_type):
    """Return the most recent broadcast of *event_type* (or None)."""
    calls = [c for c in broadcaster.broadcast_event.await_args_list
             if c.args[0] == event_type]
    return calls[-1] if calls else None


@pytest.fixture
def mock_broadcaster(client):
    """Replace the app broadcaster with a mock and pause the worker so no
    background completion events interfere with assertions (the mock
    pipeline would happily "generate" otherwise)."""
    from unittest.mock import AsyncMock
    worker = client._transport.app.state.worker
    broadcaster = client._transport.app.state.broadcaster
    worker.pause()
    broadcaster.broadcast_event = AsyncMock()
    return broadcaster


@pytest.mark.asyncio
async def test_cancel_pending_item_broadcasts_event(client, mock_broadcaster):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    resp = await client.delete(f"/api/v1/queue/default/i/{item_id}")
    assert resp.status_code == 200
    assert resp.json()["cancelled"] is True
    call = _last_broadcast(mock_broadcaster, "queue_item_cancelled")
    assert call is not None
    assert call.args[1] == {"item_id": item_id}


@pytest.mark.asyncio
async def test_clear_queue_broadcasts_cancelled_events(client, mock_broadcaster):
    first = await enqueue_one(client)
    second = await enqueue_one(client)
    ids = {first["item_ids"][0], second["item_ids"][0]}
    resp = await client.put("/api/v1/queue/default/clear")
    assert resp.status_code == 200
    assert resp.json()["cancelled_count"] == 2
    calls = [c for c in mock_broadcaster.broadcast_event.await_args_list
             if c.args[0] == "queue_item_cancelled"]
    assert {c.args[1]["item_id"] for c in calls} == ids


@pytest.mark.asyncio
async def test_move_front_broadcasts_queue_updated(client, mock_broadcaster):
    await enqueue_one(client)
    second = await enqueue_one(client)
    item_id = second["item_ids"][0]
    resp = await client.put(f"/api/v1/queue/default/i/{item_id}/move_front")
    assert resp.status_code == 200
    call = _last_broadcast(mock_broadcaster, "queue_updated")
    assert call is not None
    assert call.args[1] == {"action": "move_front", "item_id": item_id}


@pytest.mark.asyncio
async def test_prune_broadcasts_queue_updated(client, mock_broadcaster):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    await client.delete(f"/api/v1/queue/default/i/{item_id}")  # make it terminal
    mock_broadcaster.broadcast_event.reset_mock()
    resp = await client.put("/api/v1/queue/default/prune")
    assert resp.status_code == 200
    assert resp.json()["pruned_count"] == 1
    call = _last_broadcast(mock_broadcaster, "queue_updated")
    assert call is not None
    assert call.args[1]["action"] == "prune"


@pytest.mark.asyncio
async def test_prune_queue(client):
    resp = await client.put("/api/v1/queue/default/prune")
    assert resp.status_code == 200
    assert "pruned_count" in resp.json()


@pytest.mark.asyncio
async def test_enqueue_high_priority_rank(client):
    body = make_enqueue_body()
    body["batch"]["priority"] = 2
    resp = await client.post(
        "/api/v1/queue/default/enqueue_batch", json=body,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 1
    assert data["items"][0]["priority_value"] == 2


@pytest.mark.asyncio
async def test_list_is_ordered_by_priority_then_serial(client):
    """Higher rank renders before lower rank; equal ranks keep submission order."""
    await enqueue_one(client)                  # rank 1  (serial 1)
    await enqueue_one(client)                  # rank 1  (serial 2)
    high_body = make_enqueue_body()
    high_body["batch"]["priority"] = 5
    await client.post("/api/v1/queue/default/enqueue_batch", json=high_body)
    mid_body = make_enqueue_body()
    mid_body["batch"]["priority"] = 3
    await client.post("/api/v1/queue/default/enqueue_batch", json=mid_body)

    resp = await client.get("/api/v1/queue/default/")
    ranks = [it["priority_value"] for it in resp.json()["items"]]
    assert ranks == [5, 3, 1, 1]


@pytest.mark.asyncio
async def test_list_queue(client):
    await enqueue_one(client)
    resp = await client.get("/api/v1/queue/default/")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert len(data["items"]) >= 1


# ---------------------------------------------------------------------------
# Paged / filtered listing (backend-computed)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_queue_pagination(client):
    for _ in range(5):
        await enqueue_one(client)

    resp = await client.get("/api/v1/queue/default/?limit=2")
    data = resp.json()
    assert len(data["items"]) == 2
    assert data["total"] == 5
    assert data["has_more"] is True
    first_ids = [i["item_id"] for i in data["items"]]

    resp = await client.get("/api/v1/queue/default/?limit=2&offset=2")
    data = resp.json()
    assert len(data["items"]) == 2
    assert data["has_more"] is True

    resp = await client.get("/api/v1/queue/default/?limit=2&offset=4")
    data = resp.json()
    assert len(data["items"]) == 1
    assert data["has_more"] is False

    # Pages don't overlap.
    all_ids = first_ids + [i["item_id"] for i in (
        (await client.get("/api/v1/queue/default/?limit=2&offset=2")).json()["items"]
    )]
    assert len(set(all_ids)) == 4


@pytest.mark.asyncio
async def test_list_queue_metadata(client):
    await enqueue_one(client)
    data = (await client.get("/api/v1/queue/default/")).json()
    for key in ("summary", "models", "total", "has_more", "priority_count"):
        assert key in data
    assert data["total"] == 1
    assert data["summary"]["pending"] >= 1
    assert "priority_value" in data["items"][0]
    assert "created_at" in data["items"][0]


@pytest.mark.asyncio
async def test_list_queue_status_filter(client):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    await client.delete(f"/api/v1/queue/default/i/{item_id}")

    resp = await client.get("/api/v1/queue/default/?status=cancelled")
    data = resp.json()
    assert data["total"] == 1
    assert data["items"][0]["status"] == "cancelled"

    resp = await client.get("/api/v1/queue/default/?status=bogus,pending")
    data = resp.json()
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_list_queue_active_state(client):
    data = await enqueue_one(client)
    item_id = data["item_ids"][0]
    await client.delete(f"/api/v1/queue/default/i/{item_id}")

    resp = await client.get("/api/v1/queue/default/?status=pending,processing")
    data = resp.json()
    assert data["total"] == 0  # the only item was cancelled


@pytest.mark.asyncio
async def test_list_queue_model_filter(client):
    await enqueue_one(client, batch=dict(
        prompt="model a prompt", model_key="model_a", board_id="test_board",
    ))
    await enqueue_one(client, batch=dict(
        prompt="model b prompt", model_key="model_b", board_id="test_board",
    ))

    resp = await client.get("/api/v1/queue/default/?model=model_a")
    data = resp.json()
    assert data["total"] == 1
    assert data["items"][0]["model_key"] == "model_a"

    # models list is unfiltered — both models present.
    models = {m["model_key"] for m in data["models"]}
    assert models == {"model_a", "model_b"}


@pytest.mark.asyncio
async def test_list_queue_search_case_insensitive(client):
    await enqueue_one(client, batch=dict(
        prompt="A Beautiful Landscape", model_key="test_model", board_id="test_board",
    ))
    await enqueue_one(client, batch=dict(
        prompt="a grumpy city", model_key="test_model", board_id="test_board",
    ))

    resp = await client.get("/api/v1/queue/default/?q=beautiful")
    data = resp.json()
    assert data["total"] == 1
    assert data["items"][0]["prompt"] == "A Beautiful Landscape"


@pytest.mark.asyncio
async def test_enqueue_ranked_item_reflects_in_list(client):
    body = make_enqueue_body()
    body["batch"]["priority"] = 3
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json=body)
    item_id = resp.json()["items"][0]["item_id"]

    data = (await client.get("/api/v1/queue/default/")).json()
    entry = next(i for i in data["items"] if i["item_id"] == item_id)
    assert entry["priority_value"] == 3
    assert data["priority_count"] >= 1


@pytest.mark.asyncio
async def test_list_sorts_higher_rank_first(client):
    normal = await enqueue_one(client)
    boosted = await enqueue_one(client)
    boosted_id = boosted["item_ids"][0]

    # Move the second item to the front — bumps its rank above the first.
    resp = await client.put(f"/api/v1/queue/default/i/{boosted_id}/move_front")
    assert resp.status_code == 200

    data = (await client.get("/api/v1/queue/default/")).json()
    items = data["items"]
    order = [i["item_id"] for i in items]
    normal_id = normal["item_ids"][0]
    assert order.index(boosted_id) < order.index(normal_id)
    entry = items[order.index(boosted_id)]
    assert entry["priority_value"] == 2  # max(1) + 1


# ---------------------------------------------------------------------------
# VAE slicing (queue-level OOM fallback)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_status_includes_vae_slicing(client):
    resp = await client.get("/api/v1/queue/default/status")
    assert resp.status_code == 200
    assert "vae_slicing" in resp.json()


@pytest.mark.asyncio
async def test_set_vae_slicing(client):
    resp = await client.put(
        "/api/v1/queue/default/vae_slicing", json={"vae_slicing": True}
    )
    assert resp.status_code == 200
    assert resp.json()["vae_slicing"] is True

    status = await client.get("/api/v1/queue/default/status")
    assert status.json()["vae_slicing"] is True

    resp = await client.put(
        "/api/v1/queue/default/vae_slicing", json={"vae_slicing": False}
    )
    assert resp.status_code == 200
    assert resp.json()["vae_slicing"] is False

    status = await client.get("/api/v1/queue/default/status")
    assert status.json()["vae_slicing"] is False


# ---------------------------------------------------------------------------
# Crop params tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_with_crop_params(client):
    """Enqueue with crop params — verify 200 response."""
    data = await enqueue_one(client, batch=dict(
        prompt="crop test",
        model_key="test_model",
        board_id="test_board",
        init_image="dummy.png",
        strength=0.8,
        crop_left=0.1,
        crop_top=0.2,
        crop_width=0.5,
        crop_height=0.6,
    ))
    assert len(data["item_ids"]) == 1
    assert data["items"][0]["crop_left"] == 0.1
    assert data["items"][0]["crop_top"] == 0.2
    assert data["items"][0]["crop_width"] == 0.5
    assert data["items"][0]["crop_height"] == 0.6


@pytest.mark.asyncio
async def test_enqueue_without_crop_params_defaults(client):
    """Enqueue without crop params — verify default 0.0 values in queue item."""
    data = await enqueue_one(client, batch=dict(
        prompt="no crop",
        model_key="test_model",
        board_id="test_board",
    ))
    assert data["items"][0]["crop_left"] == 0.0
    assert data["items"][0]["crop_top"] == 0.0
    assert data["items"][0]["crop_width"] == 0.0
    assert data["items"][0]["crop_height"] == 0.0


@pytest.mark.asyncio
async def test_img2img_crop_backward_compat(client):
    """Enqueue with init_image but no crop params — still works (all 0 defaults)."""
    import PIL.Image as PILImage
    from backend.config import settings
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    src_img = PILImage.new("RGB", (256, 256), "blue")
    src_name = "backward_compat.png"
    src_img.save(settings.images_dir / src_name)

    data = await enqueue_one(client, batch=dict(
        prompt="backward compat",
        model_key="test_model",
        board_id="test_board",
        init_image=src_name,
        strength=0.75,
    ))
    assert len(data["item_ids"]) == 1
    assert data["items"][0]["crop_width"] == 0.0


# ---------------------------------------------------------------------------
# Per-generation CFG null (SANA trained y_embedding vs "") — diffusers-ui-gs7
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_defaults_to_trained_null(client):
    """Absent field → "trained", i.e. exactly the pre-switch behaviour."""
    data = await enqueue_one(client, batch=dict(
        prompt="null default", model_key="test_model", board_id="test_board",
    ))
    assert data["items"][0]["null_conditioning"] == "trained"


@pytest.mark.asyncio
async def test_enqueue_empty_string_null_round_trips(client):
    """The choice is echoed on enqueue and survives a queue re-read."""
    data = await enqueue_one(client, batch=dict(
        prompt="null empty", negative_prompt="", model_key="test_model",
        board_id="test_board", null_conditioning="empty",
    ))
    assert data["items"][0]["null_conditioning"] == "empty"

    listed = (await client.get("/api/v1/queue/default/")).json()["items"]
    item = next(i for i in listed if i["item_id"] == data["item_ids"][0])
    assert item["null_conditioning"] == "empty"


@pytest.mark.asyncio
async def test_enqueue_rejects_unknown_null_conditioning(client):
    resp = await client.post(
        "/api/v1/queue/default/enqueue_batch",
        json=make_enqueue_body(batch=dict(
            prompt="bogus", model_key="test_model", board_id="test_board",
            null_conditioning="gibberish",
        )),
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_resubmit_keeps_null_conditioning(client):
    data = await enqueue_one(client, batch=dict(
        prompt="resubmit null", model_key="test_model", board_id="test_board",
        null_conditioning="empty",
    ))
    resp = await client.post(
        f"/api/v1/queue/default/i/{data['item_ids'][0]}/resubmit")
    assert resp.status_code == 200
    new_id = resp.json()["item_id"]
    listed = (await client.get("/api/v1/queue/default/")).json()["items"]
    item = next(i for i in listed if i["item_id"] == new_id)
    assert item["null_conditioning"] == "empty"



# ---------------------------------------------------------------------------
# Optional board_id — diffusers-ui-t94
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_without_board_id_is_accepted(client):
    """README_API.md documents board_id as optional. Omitting it must enqueue the
    item with a null board; the worker then records the image into its default
    board (PipelineWorker._record_in_gallery — covered in tests/unit/test_worker.py)."""
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json={
        "batch": {"prompt": "no board", "model_key": "test_model"},
    })
    assert resp.status_code == 200
    assert resp.json()["items"][0]["board_id"] is None


@pytest.mark.asyncio
async def test_enqueue_with_null_board_id_is_accepted(client):
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json={
        "batch": {"prompt": "null board", "model_key": "test_model", "board_id": None},
    })
    assert resp.status_code == 200
    assert resp.json()["items"][0]["board_id"] is None


@pytest.mark.asyncio
async def test_graph_format_without_canvas_board_stays_null(client):
    """The legacy parser used str() a missing board into the literal "None"."""
    key = await _install(client, "sd-1", "SD graph")
    body = {
        "batch": {
            "data": [[{"field_name": "seed", "items": [7]},
                      {"field_name": "positive_prompt", "items": ["graph cat"]}]],
            "graph": {"nodes": {
                "sd1_model_loader": {"model": key},
                "noise": {"width": 512, "height": 512},
                "denoise_latents": {"steps": 20, "cfg_scale": 7.5},
                "canvas_output": {},
            }},
        },
    }
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json=body)
    assert resp.status_code == 200
    item = resp.json()["items"][0]
    assert item["board_id"] is None
    # an absent scheduler means "base default", resolved in the route
    assert item["sampler"] == "dpmpp_2m"


# ---------------------------------------------------------------------------
# Sampler policy per base — diffusers-ui-43e
# ---------------------------------------------------------------------------

async def _install(client, base: str, name: str) -> str:
    resp = await client.post(
        f"/api/v2/models/install?source=org/{name}",
        json={"name": name, "base": base, "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 200
    return resp.json()["key"]


async def _enqueue(client, key: str, **batch) -> tuple[int, dict]:
    body = make_enqueue_body(batch=dict(
        prompt=batch.pop("prompt", "sampler policy"), model_key=key,
        board_id="test_board", **batch,
    ))
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json=body)
    return resp.status_code, resp.json()


@pytest.mark.asyncio
async def test_omitted_sampler_uses_the_base_default(client):
    """SANA is a flow-prediction base: an omitted sampler must NOT inherit the
    SD-family euler_a (that request died mid-denoise)."""
    key = await _install(client, "sana", "SANA 1.5")
    status, data = await _enqueue(client, key)
    assert status == 200
    assert data["items"][0]["sampler"] == "euler_flowmatch_dynshift"


@pytest.mark.asyncio
async def test_omitted_sampler_on_sd_base(client):
    key = await _install(client, "sd-1", "SD 1.5")
    status, data = await _enqueue(client, key)
    assert status == 200
    assert data["items"][0]["sampler"] == "dpmpp_2m"


@pytest.mark.asyncio
async def test_flow_sampler_rejected_for_sd_base(client):
    """The mismatch is a request error, reported at submission rather than after
    the model load and a minute of denoising."""
    key = await _install(client, "sdxl", "SDXL")
    status, data = await _enqueue(client, key, sampler="euler_flowmatch_dynshift")
    assert status == 422
    assert "euler_flowmatch_dynshift" in data["detail"] and "sdxl" in data["detail"]


@pytest.mark.asyncio
async def test_epsilon_sampler_rejected_for_sana(client):
    key = await _install(client, "sana", "SANA eps")
    status, data = await _enqueue(client, key, sampler="euler_a")
    assert status == 422
    assert "euler_flowmatch_dynshift" in data["detail"]
    assert not data.get("items")


@pytest.mark.asyncio
async def test_flow_bases_accept_any_sampler_name_because_they_ignore_it(client):
    """scheduler_swap=False bases keep their serialized scheduler, so the field is
    inert — legacy clients may send anything (contract in test_openmoss_api.py)."""
    key = await _install(client, "openmoss", "MOSS")
    status, data = await _enqueue(client, key, sampler="euler_a")
    assert status == 200
    assert data["items"][0]["sampler"] == "euler_a"


@pytest.mark.asyncio
async def test_sampler_of_an_unregistered_model_is_not_validated(client):
    """No registry entry → no base → nothing to check against; the worker reports
    the missing model instead."""
    status, data = await _enqueue(client, "no-such-key", sampler="euler_a")
    assert status == 200
    assert data["items"][0]["sampler"] == "euler_a"


@pytest.mark.asyncio
async def test_bases_endpoint_serves_allowed_samplers(client):
    """frontend/bases.js builds the sampler select from this key."""
    rows = {b["id"]: b for b in (await client.get("/api/v2/models/bases")).json()["bases"]}
    assert rows["sana"]["allowed_samplers"][0] == "euler_flowmatch_dynshift"
    assert "euler_a" in rows["sd-1"]["allowed_samplers"]
    assert "euler_a" not in rows["sana"]["allowed_samplers"]


# ---------------------------------------------------------------------------
# CFG lock for distilled variants — diffusers-ui-zqz
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_rejects_off_lock_cfg_on_turbo_variant(client):
    """Z-Image Turbo bakes guidance into the weights (9-step distillation).
    A CFG above the locked value re-adds the uncond branch the distillation
    removed — that must be a 422 at submission, not a corrupted render
    minutes and one model-load later."""
    key = await _install(client, "zimage", "Z-Image-Turbo")
    status, data = await _enqueue(client, key, cfg=4.0)
    assert status == 422
    assert "Z-Image-Turbo" in data["detail"] and "CFG" in data["detail"]
    assert not data.get("items")


@pytest.mark.asyncio
async def test_enqueue_accepts_the_locked_cfg_value(client):
    key = await _install(client, "zimage", "Z-Image-Turbo")
    status, data = await _enqueue(client, key, cfg=0.0)
    assert status == 200
    assert data["items"][0]["cfg"] == 0.0


@pytest.mark.asyncio
async def test_omitted_cfg_defaults_to_7_5_and_breaks_the_lock(client):
    """BatchParams.cfg's legacy default (7.5) is NOT exempt — a locked model
    needs the caller to send the baked value explicitly. The 422 message names
    it, so legacy clients recover from the error text alone."""
    key = await _install(client, "krea2", "Krea-2-Turbo")
    status, data = await _enqueue(client, key)
    assert status == 422
    assert "Krea-2-Turbo" in data["detail"]


@pytest.mark.asyncio
async def test_cfg_stays_free_for_non_distilled_model_on_locked_base(client):
    """The lock is variant-keyed, not base-keyed: a future non-distilled
    Z-Image checkpoint keeps the user's CFG, and so does a sana whose name
    merely happens to contain 'turbo' (its base has no cfg_locked row)."""
    key = await _install(client, "zimage", "Z-Image-Base")
    status, _ = await _enqueue(client, key, cfg=4.0)
    assert status == 200
    key = await _install(client, "sana", "SANA-1.5-turbo")
    status, _ = await _enqueue(client, key, cfg=4.5)
    assert status == 200


@pytest.mark.asyncio
async def test_bases_endpoint_serves_cfg_lock(client):
    """frontend/bases.js cfgLockForModel reads cfg_locked from this row."""
    rows = {b["id"]: b for b in (await client.get("/api/v2/models/bases")).json()["bases"]}
    assert rows["zimage"]["variant_defaults"] == [
        {"substring": "turbo", "steps": 9, "cfg": 0.0, "cfg_locked": True}]
    assert rows["sana"]["variant_defaults"] == []


@pytest.mark.asyncio
async def test_per_model_cfg_locked_flag_install_patch_and_rename(client):
    """Explicit cfg_locked on install/PATCH overrides the 'turbo' name heuristic
    and survives model renames."""
    # 1. Install without 'turbo' in name, explicitly locked
    resp = await client.post(
        "/api/v2/models/install?source=org/custom-distilled",
        json={"name": "Custom Distilled", "base": "zimage",
              "source_type": "hf_repo_id", "cfg_locked": True},
    )
    assert resp.status_code == 200
    m = resp.json()
    assert m["cfg_locked"] is True
    key = m["key"]

    status, _ = await _enqueue(client, key, cfg=4.0)
    assert status == 422
    status, _ = await _enqueue(client, key, cfg=0.0)
    assert status == 200

    # 2. Rename preserves the explicit lock
    patch = await client.patch(f"/api/v2/models/{key}", json={"name": "Renamed Checkpoint"})
    assert patch.status_code == 200
    assert patch.json()["cfg_locked"] is True
    status, _ = await _enqueue(client, key, cfg=4.0)
    assert status == 422

    # 3. PATCH cfg_locked=False unlocks CFG even if renamed to contain 'turbo'
    patch = await client.patch(
        f"/api/v2/models/{key}",
        json={"name": "Z-Image-Turbo-Unlocked", "cfg_locked": False},
    )
    assert patch.status_code == 200
    assert patch.json()["cfg_locked"] is False
    status, _ = await _enqueue(client, key, cfg=4.0)
    assert status == 200


@pytest.mark.asyncio
async def test_resubmit_of_a_sana_item_keeps_its_flow_sampler(client):
    key = await _install(client, "sana", "SANA resubmit")
    _status, data = await _enqueue(client, key)
    item_id = data["items"][0]["item_id"]
    resp = await client.post(f"/api/v1/queue/default/i/{item_id}/resubmit")
    assert resp.status_code == 200
    listed = (await client.get("/api/v1/queue/default/")).json()["items"]
    item = next(i for i in listed if i["item_id"] == resp.json()["item_id"])
    assert item["sampler"] == "euler_flowmatch_dynshift"
