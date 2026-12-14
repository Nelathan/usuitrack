"""Release diagnostics tests (`usuitrack.diagnostics.weight_reads` and `READS`)."""

import math

import pytest
import torch

from usuitrack import UsuiTrack
from usuitrack.diagnostics import READS, WEIGHT_READS, weight_reads


def test_weight_reads_handles_2d_3d_max_norm_and_reference_norms():
    gen = torch.Generator().manual_seed(0)
    w_small = torch.nn.Parameter(torch.randn(16, 48, generator=gen))
    w_large = torch.nn.Parameter(torch.randn(96, 160, generator=gen))
    w_stack = torch.nn.Parameter(torch.randn(3, 32, 64, generator=gen))
    w_rank1 = torch.nn.Parameter(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))

    opt = UsuiTrack(
        [
            {"params": [w_small, w_large], "max_norm": 10.0},
            {"params": [w_stack], "max_norm": 8.0},
            {"params": [w_rank1], "max_norm": 4.0},
        ],
        lr=1e-3,
    )
    roles = {w_small: "mlp", w_large: "mlp", w_stack: "conv", w_rank1: "rank1"}

    def exact(w):
        sv = torch.linalg.svdvals(w.detach().float())
        s = min(w.shape)
        f2 = sv.square().sum().item()
        return f2, (f2 / sv[0].square().item()) / s, (f2**2 / sv.pow(4).sum().item()) / s

    slices = [w_small, w_large, *w_stack.unbind(0), w_rank1]
    ex = [exact(sl) for sl in slices]

    # 1. Ceiling-anchored via group max_norm.
    bounded = opt.weight_reads(roles=roles)
    assert set(WEIGHT_READS) <= set(bounded)
    total_f2 = sum(item[0] for item in ex)
    total_ceil2 = 2 * 10.0**2 + 3 * 8.0**2 + 4.0**2
    assert bounded["weights/norm"] == pytest.approx(math.sqrt(total_f2), rel=1e-5)
    assert bounded["weights/norm_ratio"] == pytest.approx(math.sqrt(total_f2 / total_ceil2), rel=1e-5)
    assert bounded["weights/stable_rank"] == pytest.approx(sum(item[1] for item in ex) / len(ex), abs=1e-3)
    assert bounded["weights/participation"] == pytest.approx(sum(item[2] for item in ex) / len(ex), rel=1e-5)
    assert bounded["stable_rank/conv"] == pytest.approx(sum(item[1] for item in ex[2:5]) / 3, rel=1e-5)
    assert bounded["participation/conv"] == pytest.approx(sum(item[2] for item in ex[2:5]) / 3, rel=1e-5)
    assert bounded["stable_rank/rank1"] == pytest.approx(0.5, rel=1e-5)
    assert bounded["participation/rank1"] == pytest.approx(0.5, rel=1e-5)

    # 2. Init-anchored via reference_norms overrides max_norm.
    ref_norms = {p: p.detach().float().norm().item() for p in (w_small, w_large, w_stack, w_rank1)}
    with torch.no_grad():
        w_stack.mul_(2.0)
    anchored = opt.weight_reads(roles=roles, reference_norms=ref_norms)
    assert anchored["norm_ratio/conv"] == pytest.approx(2.0, rel=1e-5)
    assert anchored["norm_ratio/mlp"] == pytest.approx(1.0, rel=1e-5)
    assert anchored["norm_ratio/rank1"] == pytest.approx(1.0, rel=1e-5)

    # 3. Unbounded optimizer without reference_norms omits norm_ratio.
    plain = UsuiTrack([torch.nn.Parameter(torch.randn(16, 16, generator=gen))]).weight_reads()
    assert "weights/norm_ratio" not in plain
    assert "weights/norm" in plain and "weights/stable_rank" in plain and "weights/participation" in plain


def test_weight_reads_empty_or_non_matrix_groups_return_empty():
    assert weight_reads([]) == {}
    assert weight_reads([{"params": [torch.nn.Parameter(torch.randn(16))]}]) == {}


def test_reads_keys_match_emitted_diagnostics():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(128, 96))
    opt = UsuiTrack([w], lr=1e-3, diagnostics=True)
    w.grad = torch.randn_like(w)
    opt.step()
    drained = opt.pop_diagnostics()
    assert set(drained) == set(READS)


def test_tracker_health_reads_measure_participation_aim_share_and_speed():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(128, 96))
    opt = UsuiTrack([w], lr=1e-3, rank_fraction=0.25, diagnostics=True)
    r = opt.state[w]["frame"].shape[1]
    assert r == 32

    # Step 1: M_0 = 0 so A_1 = 0, frame holds still (speed = 0, aim_orthogonal_share = 0),
    # and a rank-1 gradient produces a rank-1 moment with participation = 1 / r.
    u = torch.randn(128, 1)
    v = torch.randn(1, 96)
    w.grad = u @ v
    opt.step()
    d1 = opt.pop_diagnostics()
    assert d1["aim_orthogonal_share"] == pytest.approx(0.0, abs=1e-6)
    assert d1["transport_speed"] == pytest.approx(0.0, abs=1e-6)
    assert d1["moment_participation"] == pytest.approx(1.0 / r, rel=1e-4)

    # Step 2: M_1 is rank-1, so A_2 = G_2^T M_1 is rank-1, and S_1 = 0 sets D = 0.5*I,
    # turning 1 of r planes by atan(0.5 * tan(TRACKER_ETA_MAX)).
    from usuitrack.optimizer import TRACKER_ETA_MAX

    w.grad = torch.randn_like(w)
    opt.step()
    d2 = opt.pop_diagnostics()
    assert 0.0 < d2["aim_orthogonal_share"] <= 1.0
    half_snap = math.sin(math.atan(0.5 * math.tan(TRACKER_ETA_MAX)))
    assert d2["transport_speed"] == pytest.approx(half_snap / math.sqrt(r), rel=5e-2)
    assert d2["moment_participation"] > 1.0 / r

    # Step 3: M_2 is now full-rank, so A_3 = G_3^T M_2 moves all r planes modulated by soft_gate(S_2).
    from usuitrack import frame
    from usuitrack.optimizer import TRACKER_ETA

    w.grad = torch.randn_like(w)
    opt.step()
    d3 = opt.pop_diagnostics()
    eta3 = frame.follow_eta(opt.state[w]["moment"], opt.state[w]["ema_weight"], 0.95, TRACKER_ETA, TRACKER_ETA_MAX)
    assert 0.0 < d3["aim_orthogonal_share"] <= 1.0
    assert 0.25 * math.sin(float(eta3)) < d3["transport_speed"] <= math.sin(float(eta3)) * 1.02
