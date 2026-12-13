"""The update's direction: Aurora's row balance, then the Newton-Schulz polar map.

SPEC step 4. Both are reimplemented from their methods; neither is a runtime
dependency.
"""

from __future__ import annotations

import contextlib
import math

import torch
from torch import Tensor

# Per-step-tuned quintic schedule of the Muon lineage (see README Credits).
NEWTON_SCHULZ_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


@contextlib.contextmanager
def ieee_fp32():
    """Run fp32 CUDA matmuls at full IEEE precision, bypassing 10-bit TF32.

    `gram_polynomial` squares singular values in `X^T X` and amplifies tiny
    eigenvalues by ~10^3 across the quintic schedule; TF32 rounding (~1e-3)
    drives small eigenvalues negative and blows up singular values by >10x
    on ill-conditioned frames or moments.
    """
    prev = torch.backends.cuda.matmul.fp32_precision
    if prev != "ieee":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        yield
    finally:
        if prev != "ieee":
            torch.backends.cuda.matmul.fp32_precision = prev


def newton_schulz(matrix: Tensor, schedule: tuple[tuple[float, float, float], ...] = NEWTON_SCHULZ_COEFFICIENTS) -> Tensor:
    """Approximate polar factor of `matrix`, or of each matrix in a `[b, m, n]` stack, in fp32.

    Every iterate is `X C` for an `r x r` polynomial `C` in the short-side Gram `X^T X`, so
    the schedule runs on the Gram and one product closes it (SPEC step 4).
    """

    work = matrix.float()
    transposed = work.shape[-2] < work.shape[-1]
    tall = work.mT if transposed else work
    with ieee_fp32():
        gram = tall.mT @ tall
        polar = tall @ gram_polynomial(gram, schedule)
    return polar.mT if transposed else polar


def gram_polynomial(gram: Tensor, schedule: tuple[tuple[float, float, float], ...], *, normalize: bool = True) -> Tensor:
    """`C` with `X C` the schedule's last iterate, from symmetric `G = X^T X` `[..., r, r]`:
    on CUDA by the Triton kernels (`gram.py`), elsewhere this loop. With `normalize=False`,
    skips Frobenius scaling (used for near-identity Polar Express retraction)."""

    if gram.is_cuda:
        from .gram import polynomial

        return polynomial(gram, schedule, normalize=normalize)
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    if normalize:
        # Newton-Schulz's Frobenius normalization of X: ||X||^2 = trace G.
        scale = gram.diagonal(dim1=-2, dim2=-1).sum(-1).sqrt().clamp_min(1e-7).reciprocal()[..., None, None]
        m = gram * scale.square()
    else:
        scale = None
        m = gram
    c = None
    # With M = C^T G C the iterate's Gram, an iteration is C <- P C, M <- P^2 M:
    # every factor is a polynomial in G, so they commute.
    steps = len(schedule)
    with ieee_fp32():
        for step, (a, b, coefficient) in enumerate(schedule):
            p = a * eye + b * m + coefficient * (m @ m)
            c = (p if scale is None else p * scale) if c is None else (p @ c)
            if step < steps - 1:
                m = p @ (p @ m)
    return c


def balanced_polar(matrix: Tensor) -> Tensor:
    """Aurora's leverage balance, one iteration, then the polar map; fp32,
    per matrix of a stack.

    The tall orientation's rows are scaled to unit norm before the polar map;
    a square matrix has nothing to balance.
    """

    if matrix.shape[-2] == matrix.shape[-1]:
        return newton_schulz(matrix)
    transposed = matrix.shape[-2] < matrix.shape[-1]
    work = (matrix.mT if transposed else matrix).float()
    rows = work.norm(dim=-1, keepdim=True).clamp_min(1e-7).reciprocal()
    polar = newton_schulz(rows * work)
    return polar.mT if transposed else polar


def unit_polar(moment: Tensor) -> Tensor:
    """The moment's balanced polar factor at unit Frobenius norm.

    A polar factor of rank `r` has norm `sqrt(r)`, `r` the short side, so
    `1/sqrt(r)` makes every step a unit; its size is set against `||W||`
    where it lands.
    """

    return balanced_polar(moment).mul_(1.0 / math.sqrt(min(moment.shape[-2:])))
