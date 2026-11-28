"""Tests for exploratory ANNA + spherical e-means + UsuiTrack subspace regularizer."""

import math

import pytest
import torch
import torch.nn as nn

from experiments.anna_emeans import (
    ENGINES,
    REVIVALS,
    TRANSPORTS,
    SphericalEmeansBank,
    SubspaceAnnaRegularizer,
    exact_anna_loss,
    inverse_depth_clusters,
    normalize_activations,
)
from usuitrack import Molegrad, UsuiTrack


def test_bn_l2_blocks_constant_shift_while_l2_collapses():
    """Verify the anti-collapse and rotational-equivariance properties of the norm modes."""
    torch.manual_seed(0)
    x = torch.randn(256, 32) * 0.05 + torch.ones(1, 32) * 10.0  # tiny variation around big shift
    z_l2 = normalize_activations(x, mode="l2")
    z_bn = normalize_activations(x, mode="bn_l2")
    z_cl2 = normalize_activations(x, mode="center_l2")
    # L2-only collapses to pairwise cosine ~ 1.0; BN+L2 and center+L2 both block constant-shift collapse.
    cos_l2 = (z_l2 @ z_l2.T).mean().item()
    cos_bn = (z_bn @ z_bn.T).mean().item()
    cos_cl2 = (z_cl2 @ z_cl2.T).mean().item()
    assert cos_l2 > 0.999
    assert abs(cos_bn) < 0.05
    assert abs(cos_cl2) < 0.05
    # center_l2 is strictly rotationally equivariant; bn_l2 is not on anisotropic spectra.
    r = torch.linalg.qr(torch.randn(32, 32)).Q
    aniso = torch.randn(128, 32) * torch.linspace(1.0, 0.05, 32)
    torch.testing.assert_close(
        normalize_activations(aniso @ r, mode="center_l2"),
        normalize_activations(aniso, mode="center_l2") @ r,
        atol=1e-5,
        rtol=1e-5,
    )


def test_exact_anna_loss_is_zero_on_identical_clusters_and_has_grad():
    torch.manual_seed(0)
    # 4 well-separated clusters of 16 identical tokens each -> 15 nearest neighbors have distance 0.
    centers = torch.randn(4, 16)
    x = centers.repeat_interleave(16, dim=0).clone().requires_grad_(True)
    loss = exact_anna_loss(x, k=8, norm_mode="bn_l2")
    assert loss.item() < 1e-5
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Verify algebraic A @ z form matches explicit [N, k, d] gather in value and gradient.
    x1 = torch.randn(32, 12, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    l1 = exact_anna_loss(x1, k=5, norm_mode="bn_l2")
    l1.backward()
    z2 = normalize_activations(x2, mode="bn_l2")
    with torch.no_grad():
        sim = z2 @ z2.mT
        sim.fill_diagonal_(-float("inf"))
        idx = sim.topk(5, dim=-1).indices
    l2 = (z2.unsqueeze(1) - z2[idx]).square().sum(dim=-1).mean()
    l2.backward()
    torch.testing.assert_close(l1, l2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("revival", REVIVALS)
def test_bank_tracks_static_spherical_clusters(engine, revival):
    torch.manual_seed(42)
    k, d = 8, 32
    true_c = torch.nn.functional.normalize(torch.randn(k, d), dim=-1)
    bank = SphericalEmeansBank(
        d, k, engine=engine, alpha=0.15, rho=1.0, eta=0.3, total_steps=60, revival=revival, revival_every=5, norm_mode="l2", seed=7
    )
    first_cos = None
    for _ in range(60):
        idx = torch.randint(0, k, (256,))
        # Scale noise by 1/sqrt(d) so per-vector SNR is fixed (~0.97 max cosine).
        pts = torch.nn.functional.normalize(true_c[idx] + (0.25 / math.sqrt(d)) * torch.randn(256, d), dim=-1)
        pts.requires_grad_(True)
        loss = bank.loss(pts, update=True)
        loss.backward()
        assert torch.isfinite(pts.grad).all()
        if first_cos is None:
            first_cos = bank.last_stats.mean_cos
    # Centroids stay unit-norm and converge close to cluster centers.
    norms = bank.centroids.norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones(k), atol=1e-5, rtol=1e-5)
    assert bank.last_stats.mean_cos > 0.85
    assert bank.last_stats.mean_cos >= first_cos - 1e-3


@pytest.mark.parametrize("revival", ["mass_split", "cost_axis_split"])
def test_revival_recovers_dead_centroids(revival):
    torch.manual_seed(1)
    d, k = 16, 6
    # 4 real tight clusters, but initialize 2 centroids on opposite side so they receive 0 points.
    centers = torch.nn.functional.normalize(torch.randn(4, d).abs(), dim=-1)
    bank = SphericalEmeansBank(d, k, engine="emeans_fixed", alpha=0.2, revival=revival, revival_every=5, norm_mode="l2", seed=0)
    pts0 = torch.nn.functional.normalize(centers[torch.randint(0, 4, (256,))] + 0.05 * torch.randn(256, d), dim=-1)
    bank.loss(pts0, update=True)
    # Force last 2 centroids to negative orthant (dead).
    bank.centroids[4:] = -centers[:2]
    bank.moment[4:] = -centers[:2]
    bank.usage[4:] = 0.0
    if bank.removal_cost is not None:
        bank.removal_cost[4:] = 0.0

    for _ in range(10):
        pts = torch.nn.functional.normalize(centers[torch.randint(0, 4, (256,))] + 0.05 * torch.randn(256, d), dim=-1)
        bank.loss(pts, update=True)
    assert bank.total_revivals >= 2


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_polar_transport_preserves_geometry_under_in_span_rotation(transport):
    torch.manual_seed(0)
    d, r, k = 64, 16, 8
    q0 = torch.linalg.qr(torch.randn(d, r)).Q
    # Pure orthogonal rotation inside the same span: q1 = q0 @ R.
    rot = torch.linalg.qr(torch.randn(r, r)).Q
    q1 = q0 @ rot

    # Clustered ambient points inside span(q0) so un-transported rotation breaks alignment clearly.
    centers = torch.nn.functional.normalize(torch.randn(k, r), dim=-1)
    x_amb = (centers[torch.randint(0, k, (128,))] + 0.05 * torch.randn(128, r)) @ q0.mT
    bank = SphericalEmeansBank(r, k, engine="polar_twin", alpha=0.2, revival="cost_axis_split", norm_mode="l2", seed=0)
    z0 = x_amb @ q0
    for _ in range(5):
        bank.loss(z0, update=True)
    # Record cosine similarity before rotation.
    cos_before = (normalize_activations(z0, "l2") @ bank.centroids.mT).max(dim=-1).values.mean().item()
    bank.transport(q0, q1, mode=transport)
    z1 = x_amb @ q1
    cos_after = (normalize_activations(z1, "l2") @ bank.centroids.mT).max(dim=-1).values.mean().item()
    if transport in ("polar", "overlap"):
        assert math.isclose(cos_before, cos_after, abs_tol=1e-4)
    else:
        assert cos_after < cos_before - 0.15


def test_subspace_regularizer_wires_cleanly_with_usuitrack_and_molegrad():
    torch.manual_seed(0)
    # d=256 so rank_fraction=0.05 -> r=32 < 256/4=64 (truly subspace-tracked!).
    model = nn.Sequential(nn.Linear(256, 256, bias=False), nn.GELU(), nn.Linear(256, 256, bias=False))
    opt = UsuiTrack(
        [{"params": list(model.parameters()), "frame_init": "random"}],
        lr=1e-3,
        rank_fraction=0.05,
        side="right",
    )
    mole = Molegrad(model, opt)
    reg = SubspaceAnnaRegularizer(
        [("l0", model[0], 8), ("l2", model[2], 16)],
        optimizer=opt,
        space="subspace",
        method="emeans",
        engine="polar_twin",
        transport="polar",
    )
    assert reg._sites[0][3].dim == 32
    assert reg._sites[1][3].dim == 32

    for _ in range(6):
        x = torch.randn(64, 256)
        out = model(x)
        task_loss = out.square().mean()
        anna_loss = reg.pop_loss()
        assert anna_loss is not None and anna_loss.requires_grad
        (task_loss + 0.1 * anna_loss).backward()
        reg.snapshot_frames()
        opt.step()
        reg.transport_frames()
        opt.zero_grad()

    stats = reg.stats()
    assert set(stats.keys()) == {"l0", "l2"}
    assert all(0.0 < s.effective_k <= 16.01 for s in stats.values())
    reg.remove()
    assert mole is not None


def test_inverse_depth_clusters():
    assert inverse_depth_clusters(4, 16, 128) == [16, 32, 64, 128]
    assert inverse_depth_clusters(1, 16, 128) == [128]
