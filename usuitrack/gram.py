"""SPEC steps 4 & 6 on CUDA: the `r x r` Gram polynomial (`polar.gram_polynomial`)
and 2-step Polar Express retraction (`frame._retract_gram`) in Triton.

Two regimes cover every rank without falling back to launch-bound eager GEMMs:
  * `r <= 64`: one CTA per matrix, keeping `M`, `P`, and `C` wholly in registers
    (`32x32` or `64x64` tiles) with zero global scratch and zero barriers.
  * `r > 64`: multi-CTA symmetric upper-triangle `64x64` tiles (`BK=16`) over
    `(tri_tiles, b)` so all SMs saturate even at small batch sizes (e.g. 27B
    MLPs), fusing `P = a I + b M + c (M @ M)` into the `M @ M` epilogue and
    mirroring across the diagonal (cutting matmul FLOPs nearly in half).

Both paths skip the trivial step-0 `P @ I` multiply and the dead last-step `M`
update, and use `tf32x3` Tensor Core dots (within fp32 rounding of IEEE fp32).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

INREG_MAX_RANK = 64
MULTI_TILE = 64
MULTI_BK = 16
_COEFFICIENTS: dict[tuple, Tensor] = {}


@triton.jit
def _poly_inreg(gram_ptr, out_ptr, coeffs_ptr, R,
                STEPS: tl.constexpr, WIDTH: tl.constexpr, NORMALIZE: tl.constexpr):
    matrix = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, WIDTH)
    ri = rows[:, None]
    rj = rows[None, :]
    inside = (ri < R) & (rj < R)
    diag = (ri == rj) & (ri < R)
    base = matrix * R * R
    m = tl.load(gram_ptr + base + ri * R + rj, mask=inside, other=0.0)
    m = 0.5 * (m + tl.trans(m))
    if NORMALIZE:
        trace = tl.sum(tl.where(diag, m, 0.0))
        scale = 1.0 / tl.maximum(tl.sqrt(trace), 1e-7)
        m = m * (scale * scale)
    else:
        scale = 1.0
    c = tl.zeros((WIDTH, WIDTH), dtype=tl.float32)
    for step in tl.static_range(STEPS):
        a = tl.load(coeffs_ptr + 3 * step)
        b = tl.load(coeffs_ptr + 3 * step + 1)
        coef = tl.load(coeffs_ptr + 3 * step + 2)
        m2 = tl.dot(m, m, input_precision="tf32x3")
        p = tl.where(diag, a, 0.0) + b * m + coef * m2
        p = 0.5 * (p + tl.trans(p))
        if step == 0:
            c = p * scale
        else:
            c = tl.dot(p, c, input_precision="tf32x3")
            c = 0.5 * (c + tl.trans(c))
        if step < STEPS - 1:
            pm = tl.dot(p, m, input_precision="tf32x3")
            m = tl.dot(p, pm, input_precision="tf32x3")
            m = 0.5 * (m + tl.trans(m))
    tl.store(out_ptr + base + ri * R + rj, c, mask=inside)


@triton.jit
def _diag_scale(gram_ptr, scale_ptr, R, BLOCK: tl.constexpr):
    matrix = tl.program_id(0).to(tl.int64)
    base = matrix * R * R
    trace = 0.0
    for i in range(0, R, BLOCK):
        d = i + tl.arange(0, BLOCK)
        trace += tl.sum(tl.load(gram_ptr + base + d * (R + 1), mask=d < R, other=0.0))
    tl.store(scale_ptr + matrix, 1.0 / tl.maximum(tl.sqrt(trace), 1e-7))


@triton.jit
def _tri_coords(pid, NT):
    """Map linear upper-triangle index `pid` in `[0, NT*(NT+1)/2)` to `(ti, tj)` with `0 <= ti <= tj < NT`."""
    total = NT * (NT + 1) // 2
    rev = total - 1 - pid
    k = tl.floor((tl.sqrt(8.0 * rev.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
    while (k + 1) * (k + 2) // 2 <= rev:
        k += 1
    while k * (k + 1) // 2 > rev:
        k -= 1
    ti = NT - 1 - k
    row_start = total - (k + 1) * (k + 2) // 2
    tj = ti + (pid - row_start)
    return ti, tj


@triton.jit
def _sym_poly_step(m_ptr, p_ptr, c_ptr, scale_ptr, a, b, coef, R, NT,
                   TILE: tl.constexpr, BK: tl.constexpr, WRITE_C: tl.constexpr, SCALE_IN: tl.constexpr):
    """Compute symmetric `P = a I + b M + coef (M @ M)` on upper-triangle tile `(ti, tj)` and
    mirror `(tj, ti)`. On step 0 (`WRITE_C=True`), also emits `C = scale * P` and (when
    `SCALE_IN=True`) scales input `M` by `scale^2` on load to prevent fp32 overflow/underflow."""
    pid = tl.program_id(0)
    matrix = tl.program_id(1).to(tl.int64)
    ti, tj = _tri_coords(pid, NT)
    base = matrix * R * R
    ri = ti * TILE + tl.arange(0, TILE)
    rj = tj * TILE + tl.arange(0, TILE)
    s = tl.load(scale_ptr + matrix) if SCALE_IN else 1.0
    s2 = s * s
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    for k in range(0, R, BK):
        rk = k + tl.arange(0, BK)
        ma = tl.load(m_ptr + base + ri[:, None] * R + rk[None, :], mask=(ri[:, None] < R) & (rk[None, :] < R), other=0.0)
        mb = tl.load(m_ptr + base + rk[:, None] * R + rj[None, :], mask=(rk[:, None] < R) & (rj[None, :] < R), other=0.0)
        if SCALE_IN:
            ma = ma * s2
            mb = mb * s2
        acc = tl.dot(ma, mb, acc, input_precision="tf32x3")
    if ti == tj:
        acc = 0.5 * (acc + tl.trans(acc))
    inside_ij = (ri[:, None] < R) & (rj[None, :] < R)
    m_ij = tl.load(m_ptr + base + ri[:, None] * R + rj[None, :], mask=inside_ij, other=0.0)
    if SCALE_IN:
        m_ij = m_ij * s2
    if ti == tj:
        eye = tl.where((ri[:, None] == rj[None, :]) & (ri[:, None] < R), a, 0.0)
        p_ij = eye + b * m_ij + coef * acc
        # Symmetrize diagonal tiles so tiny rounding asymmetry cannot create complex
        # eigenvalues that the quintic schedule amplifies on ill-conditioned Grams.
        p_ij = 0.5 * (p_ij + tl.trans(p_ij))
        tl.store(p_ptr + base + ri[:, None] * R + rj[None, :], p_ij, mask=inside_ij)
        if WRITE_C:
            tl.store(c_ptr + base + ri[:, None] * R + rj[None, :], p_ij * s if SCALE_IN else p_ij, mask=inside_ij)
    else:
        p_ij = b * m_ij + coef * acc
        tl.store(p_ptr + base + ri[:, None] * R + rj[None, :], p_ij, mask=inside_ij)
        inside_ji = (rj[:, None] < R) & (ri[None, :] < R)
        tl.store(p_ptr + base + rj[:, None] * R + ri[None, :], tl.trans(p_ij), mask=inside_ji)
        if WRITE_C:
            c_ij = p_ij * s if SCALE_IN else p_ij
            tl.store(c_ptr + base + ri[:, None] * R + rj[None, :], c_ij, mask=inside_ij)
            tl.store(c_ptr + base + rj[:, None] * R + ri[None, :], tl.trans(c_ij), mask=inside_ji)


@triton.jit
def _sym_mm(a_ptr, b_ptr, out_ptr, scale_ptr, R, NT,
            TILE: tl.constexpr, BK: tl.constexpr, SCALE_B: tl.constexpr):
    """Symmetric-output matmul `out = A @ B` (`A`, `B` commuting polynomials in `G`),
    computed on upper-triangle tiles `(ti, tj)` and mirrored to `(tj, ti)`."""
    pid = tl.program_id(0)
    matrix = tl.program_id(1).to(tl.int64)
    ti, tj = _tri_coords(pid, NT)
    base = matrix * R * R
    ri = ti * TILE + tl.arange(0, TILE)
    rj = tj * TILE + tl.arange(0, TILE)
    s2 = tl.load(scale_ptr + matrix) if SCALE_B else 1.0
    s2 = s2 * s2
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    for k in range(0, R, BK):
        rk = k + tl.arange(0, BK)
        ma = tl.load(a_ptr + base + ri[:, None] * R + rk[None, :], mask=(ri[:, None] < R) & (rk[None, :] < R), other=0.0)
        mb = tl.load(b_ptr + base + rk[:, None] * R + rj[None, :], mask=(rk[:, None] < R) & (rj[None, :] < R), other=0.0)
        if SCALE_B:
            mb = mb * s2
        acc = tl.dot(ma, mb, acc, input_precision="tf32x3")
    if ti == tj:
        acc = 0.5 * (acc + tl.trans(acc))
    inside_ij = (ri[:, None] < R) & (rj[None, :] < R)
    tl.store(out_ptr + base + ri[:, None] * R + rj[None, :], acc, mask=inside_ij)
    if ti != tj:
        inside_ji = (rj[:, None] < R) & (ri[None, :] < R)
        tl.store(out_ptr + base + rj[:, None] * R + ri[None, :], tl.trans(acc), mask=inside_ji)


def polynomial(gram: Tensor, schedule: tuple[tuple[float, float, float], ...], *, normalize: bool = True) -> Tensor:
    """`polar.gram_polynomial` for a symmetric CUDA fp32 `gram` `[..., r, r]`."""

    r = gram.shape[-1]
    stack = gram.reshape(-1, r, r).contiguous()
    if stack.numel() == 0:
        return torch.empty_like(gram)
    b = stack.shape[0]
    with torch.cuda.device(gram.device):
        if r <= INREG_MAX_RANK:
            width = 32 if r <= 32 else 64
            key = (schedule, gram.device)
            if key not in _COEFFICIENTS:
                _COEFFICIENTS[key] = torch.tensor(schedule, device=gram.device, dtype=torch.float32)
            out = torch.empty_like(stack)
            _poly_inreg[(b,)](stack, out, _COEFFICIENTS[key], r, STEPS=len(schedule), WIDTH=width, NORMALIZE=normalize, num_warps=4)
            return out.reshape(gram.shape)

        nt = triton.cdiv(r, MULTI_TILE)
        tri = nt * (nt + 1) // 2
        if normalize:
            scale = torch.empty(b, device=gram.device, dtype=torch.float32)
            _diag_scale[(b,)](stack, scale, r, BLOCK=64, num_warps=2)
        else:
            scale = stack
        p = torch.empty_like(stack)
        c = torch.empty_like(stack)
        steps = len(schedule)
        t = torch.empty_like(stack) if steps > 1 else c
        m = stack
        grid = (tri, b)
        for step, (a, bb, coef) in enumerate(schedule):
            scale_in = step == 0 and normalize
            _sym_poly_step[grid](m, p, c, scale, a, bb, coef, r, nt,
                                 TILE=MULTI_TILE, BK=MULTI_BK, WRITE_C=(step == 0), SCALE_IN=scale_in,
                                 num_warps=4, num_stages=3)
            if step > 0:
                _sym_mm[grid](p, c, t, scale, r, nt, TILE=MULTI_TILE, BK=MULTI_BK, SCALE_B=False,
                              num_warps=4, num_stages=3)
                c, t = t, c
            if step < steps - 1:
                _sym_mm[grid](p, m, t, scale, r, nt, TILE=MULTI_TILE, BK=MULTI_BK, SCALE_B=scale_in,
                              num_warps=4, num_stages=3)
                if m is stack:
                    m = torch.empty_like(stack)
                _sym_mm[grid](p, t, m, scale, r, nt, TILE=MULTI_TILE, BK=MULTI_BK, SCALE_B=False,
                              num_warps=4, num_stages=3)
        return c.reshape(gram.shape)
