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

from .polar import NEWTON_SCHULZ_COEFFICIENTS, gram_polynomial, ieee_fp32

SIDES = ("auto", "left", "right")
# Ranks come in multiples of the r x r polar kernel's tile, which pads to it anyway (SPEC "Coordinates").
RANK_STEP = 32
# A rank of half the shorter side or more takes the full space: near the memory crossover where
# tracked state approaches full-space state, while keeping wide matrices tracked (SPEC "Coordinates").
FULL_SHARE = 2

# Polar Express's converged triple: two steps pull a near-orthonormal frame back
# onto the Stiefel manifold to fp32 precision (SPEC step 6).
RETRACTION_COEFFICIENTS = (1.875, -1.25, 0.375)
RETRACTION_SCHEDULE = (RETRACTION_COEFFICIENTS, RETRACTION_COEFFICIENTS)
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
    """`rank_fraction * sqrt(m n)` to the nearest multiple of `RANK_STEP`, at least one step;
    the shorter side, the full space, once that reaches half of it (SPEC "Coordinates")."""

    rows, cols = shape
    steps = max(1, math.floor(rank_fraction * math.sqrt(rows * cols) / RANK_STEP + 0.5))
    wanted = RANK_STEP * steps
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


def _retract_gram(gram: Tensor) -> Tensor:
    """Two Polar Express retraction steps on a near-identity Gram `G = T^T T`,
    restoring orthonormality to fp32 precision (`~1e-6`) for geodesic angles up
    to `0.45`, including rank-deficient tangents and `Q^T Q_+` overlaps."""

    return gram_polynomial(gram, RETRACTION_SCHEDULE, normalize=False)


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
    overlap: Tensor
    """`[r, r]`, fp32: raw `Q^T Q_+` overlap before retraction (reused by diagnostics)."""


def _addmm(base: Tensor, left: Tensor, right: Tensor, *, alpha: float = 1.0) -> Tensor:
    """`base + alpha * (left @ right)` in one fused BLAS call for 2D/3D tensors,
    avoiding an intermediate `left @ right` allocation."""

    if base.ndim == 2:
        return torch.addmm(base, left, right, beta=1.0, alpha=alpha)
    if base.ndim == 3:
        return torch.baddbmm(base, left, right, beta=1.0, alpha=alpha)
    return base + alpha * (left @ right)


def _addmm_(acc: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """In-place `acc += left @ right` in one fused BLAS call for 2D/3D tensors."""

    if acc.ndim == 2:
        return acc.addmm_(left, right)
    if acc.ndim == 3:
        return acc.baddbmm_(left, right)
    return acc.add_(left @ right)


def soft_gate(alignment: Tensor, tau_frac: float = 0.5) -> Tensor:
    """Smooth, `eigh`-free post-polar speed matrix
    `D = 0.5 * (I + S (S^2 + tau^2 I)^{-1/2})` with `tau = tau_frac * ||S||_F / r`
    (entrywise RMS of `S`, SPEC step 6).

    Normalizing `S` by `||S||_F` first makes the gate scale-invariant at every
    rank (`tau_norm = tau_frac / r`) and maps `S = 0` directly to `0.5 * I`.
    `cond(s^2 + tau_norm^2 I) <= 1 + (r / tau_frac)^2`: `FOLLOW_SCHEDULE` matches
    exact `eigh` to `<= 5e-5` for `r <= 64` and `<= 4e-3` up to `r = 256` (with
    benign under-convergence toward `0.5` at larger ranks).
    """

    s = alignment.float()
    s_norm = torch.linalg.vector_norm(s, dim=(-2, -1), keepdim=True)
    s = s / s_norm.clamp_min(1e-30)
    tau = tau_frac / s.shape[-1]
    with ieee_fp32():
        gram = s @ s
        gram.diagonal(dim1=-2, dim2=-1).add_(tau * tau)
        inv_sqrt = gram_polynomial(gram, FOLLOW_SCHEDULE)
        sig = s @ inv_sqrt
        sig = 0.5 * (sig + sig.mT)
    sig.diagonal(dim1=-2, dim2=-1).add_(1.0)
    return sig.mul_(0.5)


def follow(stored: Tensor, aim: Tensor, eta: float | Tensor = 0.07, speed: Tensor | None = None) -> Moved:
    """One Grassmann geodesic step of angle `eta` (scalar or per-frame tensor,
    valid up to `eta <= 0.45`) along the polar factor of `aim`'s horizontal
    tangent `H = A - Q (Q^T A)`, optionally modulated post-polar by symmetric
    speed matrix `speed` (`[r, r]` or `[b, r, r]`, SPEC step 6); per frame of a
    `[b, d, r]` stack too.

    `H` is normalized before Newton-Schulz so scale invariance holds even for
    tiny gradients. Because `U_H = H C` for the `r x r` Gram polynomial `C`,
    folding `tan(eta) D` into `C` forms `V = U_H (tan(eta) D)` in a single
    `[d, r] @ [r, r]` multiply, then re-projects into `Q_perp` as
    `T = V + Q (I - Q^T V) = Q + tan(eta) U_perp D`. Every eigenvalue of
    `G_T = T^T T` lies in `[1, sec^2(eta)]` for both full-rank and rank-deficient
    tangents; two Polar Express retraction steps on exact IEEE fp32 `G_T` restore
    orthonormality to fp32 precision and correct bf16 `Q` drift, with no `eigh`
    and no host sync.
    """

    q = stored.float()
    a = aim.float()
    h = _addmm(a, q, q.mT @ a, alpha=-1.0)
    a_norm = torch.linalg.vector_norm(a, dim=(-2, -1), keepdim=True)
    del a
    h_norm = torch.linalg.vector_norm(h, dim=(-2, -1), keepdim=True)
    h.div_(h_norm.clamp_min(1e-30))

    active = h_norm > 1e-5 * a_norm.clamp_min(1e-30)
    if isinstance(eta, Tensor):
        angle = eta.to(device=q.device, dtype=torch.float32)
        while angle.ndim < q.ndim:
            angle = angle.unsqueeze(-1)
        tan_eta = torch.where(active, torch.tan(angle), 0.0)
    else:
        tan_val = torch.tensor(math.tan(eta), device=q.device, dtype=torch.float32)
        tan_eta = torch.where(active, tan_val, 0.0)

    with ieee_fp32():
        # `Q` is orthonormal `[..., d, r]` so `d >= r`; fold `tan(eta) * D` into the
        # `r x r` polar factor `C` so `V = U_H (tan(eta) D) = H (C (tan(eta) D))`
        # costs one `[d, r] @ [r, r]` GEMM instead of two.
        c = gram_polynomial(h.mT @ h, FOLLOW_SCHEDULE)
        if speed is None:
            c = c * tan_eta
        else:
            c = c @ (speed.float() * tan_eta)
        v = h @ c
        del h, c
        # Re-project into Q_perp and add Q in one in-place BLAS call:
        # T = Q + (V - Q (Q^T V)) = V + Q (I - Q^T V).
        k = -(q.mT @ v)
        k.diagonal(dim1=-2, dim2=-1).add_(1.0)
        _addmm_(v, q, k)
        del k
        c_t = _retract_gram(v.mT @ v)
        # Round-to-nearest, unlike the moment: the frame moves by a real angle
        # every update, so there is no sub-ulp step to lose, and stochastic
        # rounding measured sqrt(2) more in-span rotation.
        new = (v @ c_t).to(stored.dtype)
        del v, c_t
        overlap = q.mT @ new.float()
    rotation = retract(overlap)
    aim_orthogonal_share = (h_norm / a_norm.clamp_min(1e-30)).squeeze(-1).squeeze(-1)
    return Moved(new, rotation, aim_orthogonal_share, overlap)
