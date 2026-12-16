"""Ordinary PyTorch, no framework in the way.

UsuiTrack owns 2D matrix weights and stacked 3D weights (`[k, m, n]`). Everything
else (biases, norms, embeddings) goes to a separate optimizer, here
`StochasticAdamW` for bf16-safe updates.

Three gradient lifecycles, identical math, different memory/speed profile:

  default (`Molegrad`): each subspace-tracked `nn.Linear`'s backward emits only
      the rank-`r` projection `Z` and persistence aim `A`, never materializing
      the full gradient `G`. Recommended whenever layers are standard `Linear`,
      `StackedLinear`, or `GroupedLinear`.
  --no-molegrad: ordinary `backward()` then `step()`, forming full `G`.
  --no-molegrad --release-matrix-grads: a post-accumulate-grad hook consumes
      and frees each matrix gradient as backward produces it, accumulating
      micro-batches directly into rank-sized pending work.

Run: uv run examples/train_pytorch.py [--no-molegrad] [--release-matrix-grads]
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from usuitrack import Molegrad, StochasticAdamW, UsuiTrack


class ToyModel(nn.Module):
    def __init__(self, dim: int = 128, hidden: int = 256, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(dim, hidden, bias=False), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden, bias=False), nn.LayerNorm(hidden), nn.GELU()]
        layers += [nn.Linear(hidden, dim, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_optimizers(
    model: nn.Module,
    use_molegrad: bool,
    release_matrix_grads: bool,
) -> tuple[UsuiTrack, StochasticAdamW, list[nn.Parameter]]:
    matrix_params = [p for p in model.parameters() if p.ndim in (2, 3)]
    other_params = [p for p in model.parameters() if p.ndim not in (2, 3)]
    # lr is the relative step, ||dW|| / ||W||, so it does not scale with a matrix's shape.
    matrix_opt = UsuiTrack(
        matrix_params,
        lr=1e-3,
        release_matrix_grads=release_matrix_grads and not use_molegrad,
        diagnostics=True,
    )
    if use_molegrad:
        Molegrad(model, matrix_opt)
    other_opt = StochasticAdamW(other_params, lr=1e-3, betas=(0.95, 0.95))
    return matrix_opt, other_opt, other_params


def train(use_molegrad: bool, release_matrix_grads: bool, steps: int = 50) -> float:
    torch.manual_seed(0)
    model = ToyModel()
    matrix_opt, other_opt, other_params = build_optimizers(model, use_molegrad, release_matrix_grads)
    # Any torch scheduler drives both optimizers; UsuiTrack has no built-in schedule.
    decay = lambda step: 1.0 - 0.8 * step / steps
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, decay) for opt in (matrix_opt, other_opt)]

    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        x = torch.randn(32, 128)
        target = torch.randn(32, 128)
        loss = nn.functional.mse_loss(model(x), target)
        loss.backward()

        # Matrix updates are gradient-scale invariant; clip only fallback grads.
        torch.nn.utils.clip_grad_norm_(other_params, max_norm=10.0)
        matrix_opt.step()
        other_opt.step()
        matrix_opt.zero_grad()
        other_opt.zero_grad()
        for scheduler in schedulers:
            scheduler.step()

    # Step diagnostics (means since last pop) and on-demand weight geometry.
    for name, value in sorted(matrix_opt.pop_diagnostics().items()):
        print(f"  {name:24s} {value:.4g}")
    for name, value in sorted(matrix_opt.weight_reads().items()):
        print(f"  {name:24s} {value:.4g}")
    return float(loss.detach())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-molegrad", action="store_true")
    parser.add_argument("--release-matrix-grads", action="store_true")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    final_loss = train(not args.no_molegrad, args.release_matrix_grads, args.steps)
    print(f"molegrad={not args.no_molegrad} release_matrix_grads={args.release_matrix_grads} final_loss={final_loss:.4f}")
