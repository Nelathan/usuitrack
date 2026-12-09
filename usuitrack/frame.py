"""The tracked frame: an orthonormal `Q: [d, r]` on one side of a matrix.

Every function takes the matrix *oriented* so that the frame's side is its
columns -- `G` for `right`, `G^T` for `left` -- which makes the left case the
right case on a transpose (SPEC "Coordinates"). Then the projection is `G Q`,
the lift `Z Q^T`, and the moment lives in `[other side, r]`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from .polar import NEWTON_SCHULZ_COEFFICIENTS, ieee_fp32, newton_schulz

SIDES = ("auto", "left", "right")
# Ranks come in multiples of the r x r polar kernel's tile, which pads to it anyway (SPEC "Coordinates").
RANK_STEP = 32
RANK_CAP = 256
# A rank of half the shorter side or more takes the full space: near the memory crossover where
# tracked state approaches full-space state, while keeping wide matrices tracked (SPEC "Coordinates").
FULL_SHARE = 2

# Polar Express's converged triple: one step pulls a near-orthonormal frame back
# onto the Stiefel manifold (SPEC step 6).
RETRACTION_COEFFICIENTS = (1.875, -1.25, 0.375)
# The frame's polar: Newton-Schulz, then the retraction as one more iteration on the same Gram.
FOLLOW_SCHEDULE = NEWTON_SCHULZ_COEFFICIENTS + (RETRACTION_COEFFICIENTS,)


def resolve_side(shape: torch.Size, side: str, rank: int) -> str:
    """`auto` puts the frame on the shorter side, `right` (length `n`) when
    `m >= n`: a shape guess, not an architectural one. A matrix in its full space
    takes the shorter side whatever `side` says: its moment is `[longer, shorter]`."""

    if side == "auto" or is_full(shape, rank):
        return "right" if shape[0] >= shape[1] else "left"
    return side


def is_full(shape: torch.Size, rank: int) -> bool:
    """The matrix steps in its full space, on its shorter side, with no frame (SPEC "Coordinates")."""

    return rank == min(shape)


def orient(matrix: Tensor, side: str) -> Tensor:
    return matrix if side == "right" else matrix.mT


def rank(shape: torch.Size, rank_fraction: float) -> int:
    """`rank_fraction * sqrt(m n)` to the nearest multiple of `RANK_STEP`, at least one step, at most `RANK_CAP`;
    the shorter side, the full space, once that reaches half of it (SPEC "Coordinates")."""

    rows, cols = shape
    steps = max(1, math.floor(rank_fraction * math.sqrt(rows * cols) / RANK_STEP + 0.5))
    wanted = min(RANK_STEP * steps, RANK_CAP)
    short = min(rows, cols)
    return short if FULL_SHARE * wanted >= short else wanted


def draw(length: int, rank: int, generator: torch.Generator, dtype: torch.dtype) -> Tensor:
    """A random `rank`-dim orthonormal frame on a side of `length`, in `dtype`: the QR of a Gaussian draw from
    `generator` (SPEC "Frame initialization")."""

    gaussian = torch.randn(length, rank, device=generator.device, dtype=torch.float32, generator=generator)
    return torch.linalg.qr(gaussian).Q.to(dtype).contiguous()


def project_and_aim(grad: Tensor, frame: Tensor, moment: Tensor) -> tuple[Tensor, Tensor]:
    """The held-frame projection `Z = G Q`, and the persistence aim `A = G^T M`
    built from the previous step's moment (SPEC step 2). `Z` keeps the
    gradient's dtype; the aim is fp32."""

    return grad @ frame, grad.float().mT @ moment.float()


def _polar_express_step(gram: Tensor) -> Tensor:
    a, b, c = RETRACTION_COEFFICIENTS
    correction = c * gram
    correction.diagonal(dim1=-2, dim2=-1).add_(b)
    correction = correction @ gram
    correction.diagonal(dim1=-2, dim2=-1).add_(a)
    return correction


def _retract_gram(gram: Tensor) -> Tensor:
    """Two Polar Express retraction steps on a near-identity Gram `G = T^T T`,
    restoring orthonormality to fp32 precision (`~1e-6`) for geodesic angles up
    to `0.45`, including rank-deficient tangents and `Q^T Q_+` overlaps."""

    c1 = _polar_express_step(gram)
    return c1 @ _polar_express_step(c1.mT @ gram @ c1)


def retract(frame: Tensor) -> Tensor:
    """Polar Express retraction toward the nearest orthonormal frame, per frame
    of a stack; exact to fp32 precision for frames within moderate principal angles."""

    with ieee_fp32():
        return frame @ _retract_gram(frame.mT @ frame)


def follow_eta(
    moment: Tensor,
    ema_weight: Tensor,
    beta: float,
    eta_base: float = 0.07,
    eta_max: float = 0.30,
) -> Tensor:
    """Per-matrix Grassmann geodesic angle scaled by bias-corrected moment
    coherence relative to the white-noise floor `sqrt((1 - beta) / (1 + beta))`
    (SPEC step 6). Snaps up to `eta_max` on coherent signal and cruises near
    `eta_base` once the moment sits at the white-noise floor."""

    noise_floor = math.sqrt((1.0 - beta) / (1.0 + beta))
    coherence = (torch.linalg.vector_norm(moment, dim=(-2, -1)) / ema_weight.clamp_min(1e-12)).clamp(0.0, 1.0)
    return (eta_base * (coherence / noise_floor)).clamp(max=eta_max)


class Moved(NamedTuple):
    frame: Tensor
    """The moved frame, rounded to the stored frame's dtype."""
    rotation: Tensor
    """`[r, r]`, fp32: the in-span rotation between the old and new frames as
    stored, which the moment is carried by (SPEC step 7)."""
    aim_orthogonal_share: Tensor
    """`||H||_F / ||A||_F` (`sin(phi)`) in `[0, 1]`, `0` when `A = 0`."""


def follow(stored: Tensor, aim: Tensor, eta: float | Tensor = 0.07) -> Moved:
    """One Grassmann geodesic step of angle `eta` (scalar or per-frame tensor)
    along the polar factor of `aim`'s horizontal tangent `H = A - Q (Q^T A)`
    (SPEC step 6); per frame of a `[b, d, r]` stack too.

    `H` is normalized before Newton-Schulz so scale invariance holds even for
    tiny gradients, and `U_H = polar(H)` is re-projected into `Q_perp` so any
    residual amplified on a spiky or rank-deficient `H` never leaks back into
    the span. Stepping by `T = cos(eta) Q + sin(eta) U_H` is already orthonormal
    on active planes at any `eta`; two Polar Express retraction steps on the
    exact IEEE fp32 `r x r` Gram `G_T` restore orthonormality to `~1e-6` on
    rank-deficient tangents (where inactive planes start at `cos^2(eta)`) and
    correct bf16 `Q` drift, with no `eigh` and nothing read back to the host.
    """

    q = stored.float()
    a = aim.float()
    h = a - q @ (q.mT @ a)
    a_norm = torch.linalg.vector_norm(a, dim=(-2, -1), keepdim=True)
    h_norm = torch.linalg.vector_norm(h, dim=(-2, -1), keepdim=True)
    u_h = newton_schulz(h / h_norm.clamp_min(1e-30), FOLLOW_SCHEDULE)
    u_h = torch.where(h_norm > 1e-5 * a_norm.clamp_min(1e-30), u_h, torch.zeros_like(u_h))
    u_h = u_h - q @ (q.mT @ u_h)

    if isinstance(eta, Tensor):
        angle = eta.to(device=q.device, dtype=torch.float32)
        while angle.ndim < q.ndim:
            angle = angle.unsqueeze(-1)
        cos_eta, sin_eta = torch.cos(angle), torch.sin(angle)
    else:
        cos_eta, sin_eta = math.cos(eta), math.sin(eta)

    with ieee_fp32():
        g_q = q.mT @ q
        g_u = u_h.mT @ u_h
        g_qu = q.mT @ u_h
        g_t = (cos_eta * cos_eta) * g_q + (cos_eta * sin_eta) * (g_qu + g_qu.mT) + (sin_eta * sin_eta) * g_u
        c_t = _retract_gram(g_t)
        # Round-to-nearest, unlike the moment: the frame moves by a real angle
        # every update, so there is no sub-ulp step to lose, and stochastic
        # rounding measured sqrt(2) more in-span rotation.
        new = (q @ (cos_eta * c_t) + u_h @ (sin_eta * c_t)).to(stored.dtype)
    rotation = retract(q.mT @ new.float())
    aim_orthogonal_share = (h_norm / a_norm.clamp_min(1e-30)).squeeze(-1).squeeze(-1)
    return Moved(new, rotation, aim_orthogonal_share)
