"""Integration tests: standalone `elsa` wired with `UsuiTrack` + `Molegrad`
under activation checkpointing, gradient accumulation, and `torch.compile(fullgraph=True)`."""

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

elsa_mod = pytest.importorskip("elsa")
REVIVALS, Elsa = elsa_mod.REVIVALS, elsa_mod.Elsa
from usuitrack import Molegrad, UsuiTrack


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 256) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.up = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.out(torch.nn.functional.gelu(self.up(self.ln(x))))


@pytest.mark.parametrize("attach_before_molegrad", [True, False])
def test_elsa_works_with_usuitrack_and_molegrad_either_order(attach_before_molegrad):
    torch.manual_seed(0)
    # d=256 so rank_fraction=0.05 -> r=32 < 256/4 (genuinely subspace-tracked under Molegrad).
    blk = _TinyBlock(d=256)
    mats = [blk.up.weight, blk.out.weight]
    opt = UsuiTrack([{"params": mats, "frame_init": "random"}], lr=1e-3, rank_fraction=0.05, side="right")

    if attach_before_molegrad:
        elsa = Elsa.attach(blk, names=["out"], k=8, lam=0.2, accum_steps=2, diagnostics=True)
        mole = Molegrad(blk, opt)
    else:
        mole = Molegrad(blk, opt)
        elsa = Elsa.attach(blk, names=["out"], k=8, lam=0.2, accum_steps=2, diagnostics=True)

    c0 = elsa.banks["out"].centroids.clone()
    w0 = blk.up.weight.detach().clone()
    for _ in range(2):
        x = torch.randn(4, 16, 256, requires_grad=True)
        y = checkpoint(blk, x, use_reentrant=False)
        (y.square().mean() / 2.0).backward()
    opt.step()
    elsa.step()
    opt.zero_grad()

    assert not torch.allclose(elsa.banks["out"].centroids, c0)
    assert not torch.allclose(blk.up.weight, w0)
    diag = elsa.pop_diagnostics()
    assert diag["elsa_loss"] > 0.0 and diag["grad_ratio"] > 0.0
    elsa.remove()
    assert mole is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("revival", REVIVALS)
def test_elsa_molegrad_cuda_bf16_checkpoint_compile(revival):
    torch.manual_seed(0)
    blk = _TinyBlock(d=256).to(device="cuda", dtype=torch.bfloat16)
    mats = [blk.up.weight, blk.out.weight]
    opt = UsuiTrack([{"params": mats, "frame_init": "random"}], lr=1e-3, rank_fraction=0.05, side="right")
    mole = Molegrad(blk, opt)
    elsa = Elsa.attach(blk, names=["out"], k=8, lam=0.0, accum_steps=2, revival=revival, diagnostics=True)
    compiled_blk = torch.compile(blk, fullgraph=True)

    for lam in (0.0, 0.2):
        elsa.set_strength(lam, accum_steps=2)
        for _ in range(2):
            x = torch.randn(4, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            y = checkpoint(compiled_blk, x, use_reentrant=False)
            (y.float().square().mean() / 2.0).backward()
        opt.step()
        elsa.step()
        opt.zero_grad()

    diag = elsa.pop_diagnostics()
    assert diag["elsa_loss"] > 0.0 and diag["grad_ratio"] > 0.0
    elsa.remove()
    assert mole is not None
