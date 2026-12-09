"""SPEC step 5 on CUDA: a block's weight write in two Triton passes, through a
table of weight pointers, so nothing is stacked or copied back (SPEC "Blocks").

The measure pass reads `W` for `||W||^2` and, under norm bounds, `<W, L>` and
`||L||^2` per tile, `L` the lift; the write pass reads and writes `W` once.
Both form `L = rows cols^T` in registers from the rank-sized factors, using native
bf16/fp16 Tensor Core dots (fp32 accumulate) on low-precision weights and TF32 on fp32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

TILE = 64
RANK_CHUNK = 32
GROUP_M = 8
_TL_DTYPES = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _write_pass(pointers, rows, cols, alpha, sigma, seed, partials, M, N, R,
                row_b, row_m, row_r, col_b, col_n, col_r,
                DTYPE: tl.constexpr, TILE: tl.constexpr, RANK_CHUNK: tl.constexpr, GROUP_M: tl.constexpr,
                NATIVE_DOT: tl.constexpr, WRITE: tl.constexpr, LIFT: tl.constexpr,
                FULL: tl.constexpr, STOCHASTIC: tl.constexpr):
    pid = tl.program_id(0)
    member = tl.program_id(1).to(tl.int64)
    num_m = tl.cdiv(M, TILE)
    num_n = tl.cdiv(N, TILE)
    # L2 cache swizzle: visit GROUP_M row tiles across N so `cols` stays resident in L2.
    num_in_group = GROUP_M * num_n
    group_id = pid // num_in_group
    first_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m - first_m, GROUP_M)
    tile_m = first_m + ((pid % num_in_group) % group_size_m)
    tile_n = (pid % num_in_group) // group_size_m

    weight = tl.load(pointers + member).to(tl.pointer_type(DTYPE))
    rm = tile_m * TILE + tl.arange(0, TILE)
    rn = tile_n * TILE + tl.arange(0, TILE)
    inside = (rm[:, None] < M) & (rn[None, :] < N)
    offsets = rm[:, None].to(tl.int64) * N + rn[None, :]
    # Issue W load before the R loop so its HBM latency overlaps with the lift dots.
    w = tl.load(weight + offsets, mask=inside, other=0.0).to(tl.float32)

    if LIFT and FULL:
        # The full space: `rows` is the direction itself, laid out as `W` by its strides.
        lift = tl.load(rows + member * row_b + rm[:, None] * row_m + rn[None, :] * row_r, mask=inside, other=0.0).to(tl.float32)
    elif LIFT:
        lift = tl.zeros((TILE, TILE), dtype=tl.float32)
        a_ptrs = rows + member * row_b + rm[:, None] * row_m + tl.arange(0, RANK_CHUNK)[None, :] * row_r
        c_ptrs = cols + member * col_b + rn[:, None] * col_n + tl.arange(0, RANK_CHUNK)[None, :] * col_r
        m_mask = rm[:, None] < M
        n_mask = rn[:, None] < N
        for k in range(0, R, RANK_CHUNK):
            k_mask = (k + tl.arange(0, RANK_CHUNK))[None, :] < R
            a = tl.load(a_ptrs, mask=m_mask & k_mask, other=0.0)
            c = tl.load(c_ptrs, mask=n_mask & k_mask, other=0.0)
            if NATIVE_DOT:
                lift = tl.dot(a, tl.trans(c), lift)
            else:
                lift = tl.dot(a.to(tl.float32), tl.trans(c.to(tl.float32)), lift, input_precision="tf32")
            a_ptrs += RANK_CHUNK * row_r
            c_ptrs += RANK_CHUNK * col_r

    if WRITE:
        written = tl.load(alpha + member) * w - tl.load(sigma + member) * lift
        if STOCHASTIC:
            # bf16 keeps fp32's top 16 bits: adding 16 random low bits before truncating
            # carries into bit 16 with the discarded fraction's probability.
            noise = tl.randint(tl.load(seed), (member * M * N + offsets).to(tl.uint32)) & 0xFFFF
            bits = (written.to(tl.int32, bitcast=True) + noise.to(tl.int32)) & -65536
            written = bits.to(tl.float32, bitcast=True)
        tl.store(weight + offsets, written.to(DTYPE), mask=inside)
    else:
        tile = (member * num_m + tile_m) * num_n + tile_n
        if LIFT:
            tl.store(partials + tile * 3 + 0, tl.sum(w * w))
            tl.store(partials + tile * 3 + 1, tl.sum(w * lift))
            tl.store(partials + tile * 3 + 2, tl.sum(lift * lift))
        else:
            tl.store(partials + tile, tl.sum(w * w))


def write_block(params: list[Tensor], pointers: Tensor, side: str, direction: Tensor, frames: Tensor | None,
                lr: float, fixed_scale: float | None, bounds: tuple) -> Tensor:
    """Writes `W <- W - scale lift(O)` into each of `params`, its norm clamped into `bounds`, and
    rounded once; returns each member's scale, `[b]`. `frames` `None` is the full space, `O` itself oriented back."""

    if not all(param.is_contiguous() for param in params):
        raise ValueError("UsuiTrack: the CUDA weight write needs contiguous weights")
    if params[0].dtype not in _TL_DTYPES:
        raise ValueError(f"UsuiTrack: the CUDA weight write does not support {params[0].dtype}")
    count = len(params)
    M, N = params[0].shape
    # Native bf16/fp16 Tensor Core dots (with fp32 accumulate) double lift throughput on low-precision
    # weights where `frames` already lives in `param.dtype`, keeping TF32 for fp32 weights.
    native_dot = frames is not None and params[0].dtype in (torch.bfloat16, torch.float16) and frames.dtype is params[0].dtype
    direction_arg = direction.to(frames.dtype) if native_dot else direction
    # W = rows cols^T: on the input side the moment is [out, r] and the frame [in, r]. In the full
    # space `rows` is the direction as `W`: [out, in] on the input side, transposed on the output side.
    if frames is None:
        rows = cols = direction_arg if side == "right" else direction_arg.mT
    else:
        rows, cols = (direction_arg, frames) if side == "right" else (frames, direction_arg)
    num_tiles = triton.cdiv(M, TILE) * triton.cdiv(N, TILE)
    grid = (num_tiles, count)
    shape = dict(M=M, N=N, R=direction.shape[-1], row_b=rows.stride(0), row_m=rows.stride(1), row_r=rows.stride(2),
                 col_b=cols.stride(0), col_n=cols.stride(1), col_r=cols.stride(2))
    kind = dict(DTYPE=_TL_DTYPES[params[0].dtype], TILE=TILE, RANK_CHUNK=RANK_CHUNK, GROUP_M=GROUP_M,
                NATIVE_DOT=native_dot, FULL=frames is None, STOCHASTIC=params[0].dtype is torch.bfloat16)
    bounded = bounds != (None, None)
    with torch.cuda.device(direction.device):
        if fixed_scale is None or bounded:
            partials = torch.empty(count, num_tiles, 3, device=direction.device, dtype=torch.float32) if bounded else torch.empty(count, num_tiles, device=direction.device, dtype=torch.float32)
            _write_pass[grid](pointers, rows, cols, partials, partials, partials, partials, **shape, **kind, WRITE=False, LIFT=bounded, num_warps=4, num_stages=3)
            if bounded:
                weight_sq, cross, lift_sq = partials.sum(dim=1).unbind(-1)
            else:
                weight_sq = partials.sum(dim=1)
        scale = lr * weight_sq.sqrt() if fixed_scale is None else torch.full((count,), fixed_scale, device=direction.device)
        alpha = torch.ones_like(scale)
        sigma = scale
        if bounded:
            # ||W - s L||^2 from the partials: the clamp's factor without a pass over the result.
            # A zero write has no direction to lift along and stays zero.
            norm = (weight_sq - 2.0 * scale * cross + scale * scale * lift_sq).clamp_min(0.0).sqrt()
            factor = norm.clamp(*bounds) / norm.clamp_min(1e-12)
            alpha, sigma = alpha * factor, sigma * factor
        seed = torch.randint(0, 2**31 - 1, (1,), device=direction.device, dtype=torch.int32)
        _write_pass[grid](pointers, rows, cols, alpha, sigma, seed, seed, **shape, **kind, WRITE=True, LIFT=True, num_warps=4, num_stages=3)
    return scale


BLEND_BLOCK = 1024


@triton.jit
def _blend_pass(held, projected, scale, out, partials, beta, stride, num_chunks,
                BLOCK: tl.constexpr, NEED_COSINE: tl.constexpr):
    chunk = tl.program_id(0).to(tl.int64)
    member = tl.program_id(1).to(tl.int64)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    inside = offsets < stride
    base = member * stride + offsets
    h = tl.load(held + base, mask=inside, other=0.0).to(tl.float32)
    p = tl.load(projected + base, mask=inside, other=0.0).to(tl.float32)
    m = beta * h + tl.load(scale + member) * p
    tl.store(out + base, m, mask=inside)
    if NEED_COSINE:
        slot = (member * num_chunks + chunk) * 2
        tl.store(partials + slot + 0, tl.sum(p * h))
        tl.store(partials + slot + 1, tl.sum(h * h))


def blend_moment(held: Tensor, projected: Tensor, beta: float, need_cosine: bool = False) -> tuple[Tensor, Tensor, Tensor | None]:
    """SPEC step 3 on CUDA: `M = beta * held + (1 - beta) * projected / ||projected||_F`
    in one fused pass, allocating only the fp32 output `moment` (1x instead of 6x fp32 copies).
    When `need_cosine`, accumulates `<projected, held>` and `||held||^2` in the same pass
    to return exact `grad_moment_cosine` without materializing fp32 `before` or `unit`."""

    held_c = held.contiguous()
    proj_c = projected.contiguous()
    b = held_c.shape[0]
    stride = held_c.numel() // b
    projected_norm = torch.linalg.vector_norm(proj_c, dim=(-2, -1), dtype=torch.float32)
    safe_proj_norm = projected_norm.clamp_min(1e-12)
    scale = (1.0 - beta) / safe_proj_norm
    out = torch.empty(held_c.shape, device=held_c.device, dtype=torch.float32)
    chunks = triton.cdiv(stride, BLEND_BLOCK)
    partials = torch.empty(b, chunks, 2, device=held_c.device, dtype=torch.float32) if need_cosine else scale
    with torch.cuda.device(held_c.device):
        _blend_pass[(chunks, b)](held_c, proj_c, scale, out, partials, beta, stride, chunks,
                                 BLOCK=BLEND_BLOCK, NEED_COSINE=need_cosine)
    cosine = None
    if need_cosine:
        dot_ph, norm_h_sq = partials.sum(dim=1).unbind(-1)
        # Sequential division matches `(projected / ||projected||) . before / ||before||` without norm-product overflow.
        cosine = (dot_ph / safe_proj_norm) / norm_h_sq.clamp_min(0.0).sqrt().clamp_min(1e-12)
    return out, projected_norm, cosine
