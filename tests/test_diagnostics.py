"""Release diagnostics tests (`usuitrack.diagnostics.weight_reads` and `READS`)."""

import math

import pytest
import torch

from usuitrack import UsuiTrack
from usuitrack.diagnostics import READS, WEIGHT_READS, weight_reads


def test_weight_reads_handles_2d_3d_norm_bounds_and_reference_norms():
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
