"""Unit tests for the BSF core math and checkpoint I/O (diffusers-ui-fmq.1).

Pure CPU, no model files — mirrors the Verification section of the issue.
"""

from __future__ import annotations

import json

import pytest
import torch

from backend.bsf.checkpoint import (
    list_bsf_runs,
    load_bsf_checkpoint,
    save_bsf_checkpoint,
)
from backend.bsf.model import (
    BSFConfig,
    BlockSparseFeaturizer,
    SteeringSpec,
    apply_block_steering,
    rotation_matrix_2d,
)


def make_model(d=64, num_blocks=8, block_dim=2, top_k=3, orthonormal=True, seed=0):
    torch.manual_seed(seed)
    config = BSFConfig(
        d=d, num_blocks=num_blocks, block_dim=block_dim, top_k=top_k,
        orthonormal_blocks=orthonormal,
    )
    return BlockSparseFeaturizer(config)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_config_rejects_bad_block_dim():
    with pytest.raises(ValueError):
        BSFConfig(d=16, num_blocks=4, block_dim=1, top_k=2).validate()
    with pytest.raises(ValueError):
        BSFConfig(d=4, num_blocks=4, block_dim=8, top_k=2).validate()  # b > d
    with pytest.raises(ValueError):
        BSFConfig(d=16, num_blocks=4, block_dim=2, top_k=5).validate()  # k > G


# ---------------------------------------------------------------------------
# Encode / decode shapes & Block Top-k exactness (b=2 and b=3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_dim", [2, 3])
def test_encode_decode_shapes_and_sparsity(block_dim):
    model = make_model(block_dim=block_dim, top_k=3)
    x = torch.randn(5, 7, model.config.d)

    z, norms, idx = model.encode(x)
    assert z.shape == (5, 7, model.config.num_blocks, block_dim)
    assert norms.shape == (5, 7, model.config.num_blocks)
    assert idx.shape == (5, 7, model.config.top_k)

    # Exactly k non-zero blocks per token, all others exactly zero.
    block_energy = z.abs().amax(dim=-1)                            # [5, 7, G]
    non_zero_blocks = (block_energy > 0).sum(dim=-1)
    assert torch.equal(non_zero_blocks, torch.full((5, 7), model.config.top_k))

    # Kept blocks are the k largest-norm blocks of the pre-gate activations.
    pre = model.pre_activation(x - model.mu)
    true_norms = pre.norm(dim=-1)
    top_true = true_norms.topk(model.config.top_k, dim=-1).indices
    for t in range(5):
        for s in range(7):
            assert set(idx[t, s].tolist()) == set(top_true[t, s].tolist())
            # Zeroed blocks are never larger in norm than kept ones.
            kept = true_norms[t, s][idx[t, s]].min()
            dropped = true_norms[t, s][
                torch.ones(model.config.num_blocks, dtype=torch.bool).scatter_(0, idx[t, s], False)
            ]
            assert kept >= dropped.max()

    x_hat = model.decode(z)
    assert x_hat.shape == x.shape
    # decode accepts the block-shaped z and the flattened form identically.
    assert torch.allclose(x_hat, model.decode(z.flatten(-2)))


def test_forward_matches_encode_decode():
    model = make_model()
    x = torch.randn(4, model.config.d)
    out = model.forward(x)
    z, norms, idx = model.encode(x)
    assert torch.equal(out.z, z)
    assert torch.equal(out.norms, norms)
    assert torch.equal(out.topk_indices, idx)
    assert torch.allclose(out.x_hat, model.decode(z))


def test_mu_moves_reconstruction():
    # decode(encode(x)) centers on mu: a token at the dataset mean with all
    # blocks dead would reconstruct exactly mu.
    model = make_model()
    with torch.no_grad():
        model.mu.copy_(torch.randn_like(model.mu))
    x = model.mu.clone()
    x_hat = model.forward(x).x_hat
    assert torch.allclose(x_hat, model.mu, atol=1e-5)


# ---------------------------------------------------------------------------
# Decoder block orthonormalization & isometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_dim", [2, 3])
def test_project_decoder_blocks_orthonormal(block_dim):
    model = make_model(block_dim=block_dim)
    model.project_decoder_blocks_()

    G, b, d = model.config.num_blocks, model.config.block_dim, model.config.d
    Dg = model.D.data.view(G, b, d)
    gram = Dg @ Dg.transpose(1, 2)                                 # [G, b, b]
    eye = torch.eye(b).expand(G, b, b)
    assert torch.allclose(gram, eye, atol=1e-5), (gram - eye).abs().max()

    # Row-space is preserved up to the nearest-orthogonal choice: rows are
    # unit norm and mutually orthogonal (the above), nothing degenerate.
    assert torch.isfinite(model.D.data).all()


@pytest.mark.parametrize("block_dim", [2, 3])
def test_steering_rotation_is_isometry(block_dim):
    model = make_model(block_dim=block_dim)
    model.project_decoder_blocks_()
    b, d = model.config.block_dim, model.config.d
    G = model.config.num_blocks

    torch.manual_seed(1)
    z_g = torch.randn(6, b)
    Dg = model.D.data.view(G, b, d)
    for g in (0, G // 2, G - 1):
        for theta in (0.3, 1.2, torch.pi):
            if b == 2:
                rot = rotation_matrix_2d(theta)
            else:  # a valid 3D rotation about (1,1,1)
                axis = torch.tensor([1.0, 1.0, 1.0])
                axis = axis / axis.norm()
                kx = torch.tensor([[0, -axis[2], axis[1]],
                                   [axis[2], 0, -axis[0]],
                                   [-axis[1], axis[0], 0]])
                rot = torch.eye(3) * torch.cos(torch.tensor(theta)) + torch.sin(torch.tensor(theta)) * kx \
                    + (1 - torch.cos(torch.tensor(theta))) * torch.outer(axis, axis)
            before = (z_g @ Dg[g]).norm(dim=-1)
            after = ((z_g @ rot) @ Dg[g]).norm(dim=-1)
            assert torch.allclose(before, after, atol=1e-5)


def test_project_decoder_blocks_non_orthonormal_rows_unit_norm():
    model = make_model(orthonormal=False)
    model.project_decoder_blocks_()
    row_norms = model.D.data.norm(dim=1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-6)


def test_projection_is_nearest_orthogonal():
    # The sign-fixed QR result must be the closest row-orthonormal matrix:
    # any other sign/rotation choice has strictly larger Frobenius distance.
    model = make_model(block_dim=2)
    original = model.D.data.clone().view(model.config.num_blocks, 2, model.config.d)
    model.project_decoder_blocks_()
    projected = model.D.data.view(model.config.num_blocks, 2, model.config.d)
    dist = (projected - original).pow(2).sum(dim=(1, 2))
    flipped = projected.clone()
    flipped[:, 1] = -flipped[:, 1]
    assert (dist < (flipped - original).pow(2).sum(dim=(1, 2))).all()


# ---------------------------------------------------------------------------
# Steering math
# ---------------------------------------------------------------------------


def make_grid_z(H=4, W=5, G=8, b=2, seed=2):
    torch.manual_seed(seed)
    z = torch.randn(H, W, G, b)
    # Enforce block top-k = 3 sparsity like a real encoder output would.
    norms = z.norm(dim=-1)
    keep = torch.zeros_like(norms).scatter_(-1, norms.topk(3, dim=-1).indices, 1.0)
    return z * keep.unsqueeze(-1)


def test_rotation_matrix_2d():
    r0 = rotation_matrix_2d(0.0)
    assert torch.allclose(r0, torch.eye(2), atol=1e-7)
    r90 = rotation_matrix_2d(torch.pi / 2)
    expected = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    assert torch.allclose(r90, expected, atol=1e-6)
    assert torch.allclose(r90 @ r90.T, torch.eye(2), atol=1e-6)


def test_steering_identity_is_zero_delta():
    # alpha=1, theta=0 (identity rotation) => delta_x exactly zero.
    z = make_grid_z()
    d = 32
    D = torch.randn(z.shape[2] * z.shape[3], d)
    delta = apply_block_steering(
        z, [SteeringSpec(block_id=3, alpha=1.0, rotation=rotation_matrix_2d(0.0))], D
    )
    assert delta.shape == (z.shape[0] * z.shape[1], d)
    assert (delta == 0).all()


def test_steering_alpha_zero_ablates_masked_region_only():
    H, W, G, b = 4, 5, 8, 2
    d = 32
    z = make_grid_z(H, W, G, b)
    D = torch.randn(G * b, d)
    g = 2
    mask = torch.zeros(H, W)
    mask[1:3, 2:4] = 1.0

    delta = apply_block_steering(z, [SteeringSpec(block_id=g, alpha=0.0, rotation=rotation_matrix_2d(0.7), mask=mask)], D)

    Dg = D[g * b:(g + 1) * b]
    flat_mask = mask.reshape(H * W)
    # Unmasked tokens: untouched => exactly zero delta.
    assert (delta[flat_mask == 0] == 0).all()
    # Masked tokens: alpha=0 removes the block => delta = -(z_g @ D_g).
    expected = -(z[..., g, :].reshape(H * W, b) @ Dg)
    assert torch.allclose(delta[flat_mask == 1], expected[flat_mask == 1])
    # And nothing else contributes: an unmasked token's delta ignores block g.
    assert not torch.allclose(delta[flat_mask == 0], expected[flat_mask == 0])


def test_steering_alpha_zero_no_mask_ablates_everywhere():
    H, W, G, b, d = 3, 3, 6, 2, 16
    z = make_grid_z(H, W, G, b)
    D = torch.randn(G * b, d)
    g = 1
    delta = apply_block_steering(z, [SteeringSpec(block_id=g, alpha=0.0, rotation=torch.eye(2))], D)
    expected = -(z[..., g, :].reshape(H * W, b) @ D[g * b:(g + 1) * b])
    assert torch.allclose(delta, expected)


def test_steering_full_rotation_matches_manual_delta():
    # alpha=1, theta=pi/2: z'_g = z_g @ R => delta = z_g @ (R - I) @ D_g.
    H, W, G, b, d = 2, 2, 4, 2, 8
    z = make_grid_z(H, W, G, b)
    D = torch.randn(G * b, d)
    g, theta = 3, torch.pi / 2
    rot = rotation_matrix_2d(theta)
    delta = apply_block_steering(z, [SteeringSpec(block_id=g, alpha=1.0, rotation=rot)], D)
    zg = z[..., g, :].reshape(H * W, b)
    expected = zg @ (rot - torch.eye(b)) @ D[g * b:(g + 1) * b]
    assert torch.allclose(delta, expected, atol=1e-6)


def test_steering_validates_args():
    z = make_grid_z()
    D = torch.randn(z.shape[2] * z.shape[3], 8)
    with pytest.raises(ValueError):
        apply_block_steering(z, [SteeringSpec(99, 1.0, rotation_matrix_2d(0.1))], D)
    with pytest.raises(ValueError):
        apply_block_steering(z, [SteeringSpec(0, 1.0, torch.eye(3))], D)
    with pytest.raises(ValueError):
        apply_block_steering(z, [SteeringSpec(0, 1.0, rotation_matrix_2d(0.1), mask=torch.zeros(2, 2))], D)
    with pytest.raises(ValueError):
        apply_block_steering(z.reshape(-1, z.shape[2], z.shape[3]), [], D)  # not [H, W, G, b]


# ---------------------------------------------------------------------------
# Auxiliary revival loss
# ---------------------------------------------------------------------------


def test_auxiliary_revival_loss_routes_dead_blocks_only():
    model = make_model(d=32, num_blocks=6, block_dim=2, top_k=2)
    residual = torch.randn(10, 32, requires_grad=True)
    pre_acts = model.pre_activation(residual)                     # [10, 6, 2]
    dead_mask = torch.tensor([True, False, True, False, False, True])

    loss = model.auxiliary_revival_loss(residual, pre_acts, dead_mask, k_aux=2)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss > 0
    loss.backward()

    # Only dead blocks' decoder rows receive gradient from the aux term.
    alive_rows = torch.tensor([1, 3, 4])
    dead_ids = [0, 2, 5]
    b = model.config.block_dim
    for g in alive_rows.tolist():
        assert model.D.grad[g * b:(g + 1) * b].abs().max() == 0
    for g in dead_ids:
        assert model.D.grad[g * b:(g + 1) * b].abs().max() > 0

    # No dead blocks => zero loss, no grads leaking.
    model.zero_grad(set_to_none=True)
    zero = model.auxiliary_revival_loss(residual.detach(), pre_acts.detach(),
                                        torch.zeros(6, dtype=torch.bool), 2)
    assert zero == 0


# ---------------------------------------------------------------------------
# Checkpoint round-trip
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip(tmp_path):
    model = make_model(d=48, num_blocks=6, block_dim=2, top_k=2)
    model.project_decoder_blocks_()
    metadata = {
        "model_base": "sana",
        "model_source": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        "target_layer": "transformer.transformer_blocks.18",
        "timestep_range": [0.0, 0.6],
    }
    stats = {
        "p99_norms": [1.2] * 6,
        "activation_freq": [0.3, 0.25, 0.2, 0.1, 0.1, 0.0],
        "explained_variance": 0.71,
        "dead_block_pct": 0.0,
    }
    run_dir = tmp_path / "my_first_run"
    save_bsf_checkpoint(run_dir, model, metadata, stats)

    assert (run_dir / "bsf_weights.safetensors").exists()
    written_config = json.loads((run_dir / "config.json").read_text())
    assert written_config["model_base"] == "sana"
    assert written_config["d"] == 48 and written_config["num_blocks"] == 6
    assert written_config["block_dim"] == 2 and written_config["top_k"] == 2
    assert "created_at" in written_config

    loaded = load_bsf_checkpoint(run_dir, device="cpu")
    for name in ("W", "b_enc", "D", "mu"):
        assert torch.equal(getattr(loaded.model, name), getattr(model, name)), name
    assert loaded.config["target_layer"] == metadata["target_layer"]
    assert loaded.stats == stats

    runs = list_bsf_runs(tmp_path)
    assert [r["run_name"] for r in runs] == ["my_first_run"]
    assert runs[0]["model_source"] == metadata["model_source"]
    assert runs[0]["has_index"] is False


def test_checkpoint_skips_incomplete_dirs_and_reports_index(tmp_path):
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "not_a_run.txt").write_text("junk")

    model = make_model(d=16, num_blocks=4, block_dim=2, top_k=1)
    run_dir = save_bsf_checkpoint(tmp_path / "real_run", model, {"model_base": "sana"}, {})
    (run_dir / "index").mkdir()
    (run_dir / "index" / "top_patches.json").write_text("[]")

    runs = list_bsf_runs(tmp_path)
    assert [r["run_name"] for r in runs] == ["real_run"]
    assert runs[0]["has_index"] is True
    assert "stats" not in runs[0]  # stats not required in listing

    with pytest.raises(FileNotFoundError):
        load_bsf_checkpoint(tmp_path / "empty_dir")


def test_checkpoint_rejects_shape_mismatch(tmp_path):
    model = make_model(d=16, num_blocks=4, block_dim=2, top_k=1)
    run_dir = save_bsf_checkpoint(tmp_path / "run", model, {}, {})
    # Corrupt config.json to declare a different architecture.
    config = json.loads((run_dir / "config.json").read_text())
    config["d"] = 32
    (run_dir / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="shape"):
        load_bsf_checkpoint(run_dir)


def test_list_bsf_runs_missing_dir():
    assert list_bsf_runs("does/not/exist") == []
