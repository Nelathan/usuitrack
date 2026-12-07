"""The lab reads in `experiments/lab_diagnostics.py`, on the release optimizer."""

import math

import pytest
import torch

from experiments.lab_diagnostics import ALL_READS, LabDiagnostics
from usuitrack import UsuiTrack

ROWS, COLS, RANK = 256, 160, 32
RANK_FRACTION = RANK / math.sqrt(ROWS * COLS)


def _optimizer(diagnostics, params=None):
    params = params or [torch.nn.Parameter(torch.randn(ROWS, COLS)) for _ in range(2)]
    optimizer = UsuiTrack(params, lr=1e-3, rank_fraction=RANK_FRACTION, beta=0.9)
    optimizer.diagnostics = diagnostics
    return params, optimizer


def _run(params, optimizer, steps, gradient=None):
    for _ in range(steps):
        for param in params:
            param.grad = gradient.clone() if gradient is not None else torch.randn_like(param)
        optimizer.step()


def test_every_lab_read_is_published_and_describes_itself():
    torch.manual_seed(0)
    params, optimizer = _optimizer(LabDiagnostics(snapshot_interval=2))
    _run(params, optimizer, 8)
    drained = optimizer.pop_diagnostics()
    assert set(drained) == set(ALL_READS)
    assert 0.0 < drained["transport_lag"] <= 1.0
    assert 0.0 <= drained["transport_curve"] < 1.0


def test_default_lab_diagnostics_skips_frame_motion_work():
    torch.manual_seed(0)
    diagnostics = LabDiagnostics()
    params, optimizer = _optimizer(diagnostics)
    _run(params, optimizer, 4)
    drained = optimizer.pop_diagnostics()
    assert not diagnostics._sampled
    assert "transport_lag" not in drained
    assert "transport_curve" not in drained


def test_role_reads_partition_the_fleet_only_when_asked_for():
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(ROWS, COLS)) for _ in range(3)]
    roles = {params[0]: "pair", params[1]: "pair", params[2]: "lone"}
    _params, optimizer = _optimizer(LabDiagnostics(roles=roles), params)
    _run(params, optimizer, 2)
    assert not [key for key in optimizer.pop_diagnostics() if "/" in key]

    optimizer.diagnostics = LabDiagnostics(roles=roles, role_reads=("grad_capture",))
    _run(params, optimizer, 1)
    drained = optimizer.pop_diagnostics()
    assert sorted(key for key in drained if "/" in key) == ["grad_capture/lone", "grad_capture/pair"]
    pair, lone = drained["grad_capture/pair"], drained["grad_capture/lone"]
    assert drained["grad_capture"] == pytest.approx((2 * pair + lone) / 3, rel=1e-6)


def test_frame_motion_is_sampled_across_param_groups():
    """A model may put its matrices in several groups; the sample must not
    stop at the first group the step happens to turn."""

    torch.manual_seed(0)
    left = [torch.nn.Parameter(torch.randn(COLS, ROWS)) for _ in range(2)]
    right = [torch.nn.Parameter(torch.randn(ROWS, COLS)) for _ in range(2)]
    diagnostics = LabDiagnostics(sample=4, snapshot_interval=2)
    optimizer = UsuiTrack(
        [{"params": left, "side": "left"}, {"params": right, "side": "right"}],
        lr=1e-3,
        rank_fraction=RANK_FRACTION,
    )
    optimizer.diagnostics = diagnostics
    _run(left + right, optimizer, 3)
    assert {param for param, _ in diagnostics._sampled} == set(left + right)
    assert len(diagnostics._sampled) == 4


def test_frame_motion_keeps_slices_of_a_tracked_3d_stack_separate():
    """Slices of a tracked 3D `[k, m, n]` parameter keep independent snapshots and paths."""

    torch.manual_seed(0)
    stack = torch.nn.Parameter(torch.randn(3, ROWS, COLS))
    diagnostics = LabDiagnostics(sample=4, snapshot_interval=2)
    optimizer = UsuiTrack([stack], lr=1e-3, rank_fraction=RANK_FRACTION)
    optimizer.diagnostics = diagnostics
    _run([stack], optimizer, 6)
    assert len(diagnostics._sampled) == 3
    drained = optimizer.pop_diagnostics()
    assert 0.0 < drained["transport_lag"] <= 1.0
    assert 0.0 <= drained["transport_curve"] < 1.0


def test_role_reads_reject_an_unknown_read():
    with pytest.raises(ValueError, match="role_reads"):
        LabDiagnostics(role_reads=("grad_captur",))


def test_lag_is_the_sine_of_the_principal_angle_and_blind_to_in_span_rotation():
    """Lag vanishes iff the subspace stopped, however the frame's columns turned inside it."""
    torch.manual_seed(0)
    frame, _ = torch.linalg.qr(torch.randn(64, 8))

    def lag(current, previous):
        root = current.shape[1] ** 0.5
        return float((current - previous @ (previous.mT @ current)).norm() / root)

    outside = torch.randn(64, 1)
    outside = outside - frame @ (frame.mT @ outside)
    outside = outside / outside.norm()
    for theta in (1e-4, 1e-2, 0.3):
        rotated = frame.clone()
        rotated[:, 0] = frame[:, 0] * math.cos(theta) + outside[:, 0] * math.sin(theta)
        # One plane of eight moved by theta, so the RMS sine is sin(theta)/sqrt(8).
        assert abs(lag(rotated, frame) - math.sin(theta) / math.sqrt(8)) < 1e-5

    in_span = torch.eye(8)
    in_span[0, 0] = in_span[1, 1] = math.cos(0.2)
    in_span[0, 1], in_span[1, 0] = -math.sin(0.2), math.sin(0.2)
    assert lag(frame @ in_span, frame) < 1e-6


def test_weight_reads_handles_2d_3d_norm_bounds_and_reference_norms():
    from usuitrack.diagnostics import WEIGHT_READS

    gen = torch.Generator().manual_seed(0)
    w_small = torch.nn.Parameter(torch.randn(16, 48, generator=gen))
    w_large = torch.nn.Parameter(torch.randn(96, 160, generator=gen))
    w_stack = torch.nn.Parameter(torch.randn(3, 32, 64, generator=gen))
    w_rank1 = torch.nn.Parameter(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))

    opt = UsuiTrack(
        [
            {"params": [w_small, w_large], "norm_bounds": (None, 10.0)},
            {"params": [w_stack], "norm_bounds": (None, 8.0)},
            {"params": [w_rank1], "norm_bounds": (None, 4.0)},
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

    # 1. Ceiling-anchored via group norm_bounds.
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

    # 2. Init-anchored via reference_norms overrides norm_bounds.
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
