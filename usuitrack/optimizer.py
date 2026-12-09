"""UsuiTrack: a tracked low-rank frame per matrix, a moment of unit projected
gradients inside it, and a step of the moment's polar factor at `lr` of the
weight's norm. `docs/SPEC.md` is the design; the step numbers below are its.
"""

from __future__ import annotations

import math
import warnings
import weakref
from dataclasses import dataclass, field
from collections.abc import Iterable, Mapping

import torch
from torch import Tensor
from torch.optim import Optimizer

from . import frame
from .diagnostics import Diagnostics, weight_reads as _weight_reads
from .polar import unit_polar
from .stochastic import round_into

# The frame's Grassmann geodesic angle per step, in radians (SPEC step 6):
# base cruise angle at the moment's white-noise floor, and ceiling on coherent signal.
TRACKER_ETA = 0.07
TRACKER_ETA_MAX = 0.30

# How a param group sizes its write (SPEC step 5): against the weight's norm, or
# by the matrix's shape alone.
STEP_RULES = ("trust", "fixed")

# A block's transient cap (SPEC "Blocks"): same-shaped matrices step together
# until their batched work would pass it.
BLOCK_BYTES = 256 * 2**20
# The CUDA write launches one grid row per member, and a grid's third axis holds 65535.
BLOCK_MEMBERS = 65535


@dataclass
class Prepared:
    """Phase one's output for one matrix: what `step()` needs once `G` is freed."""

    projected: Tensor
    """`Z = G Q`, oriented `[other, r]`, in the gradient's dtype."""
    aim: Tensor | None
    """The persistence action `G^T M` `[d, r]`, fp32; `None` in the full space."""
    raw_norm: Tensor
    """`||G||_F` before sanitizing when `exact_raw_norm`, else a non-finite sentinel, fp32."""
    exact_raw_norm: bool = True
    """`True` when `raw_norm` is exact `||G||_F` (single-backward `G` path), enabling `grad_capture`."""


@dataclass(eq=False)
class Block:
    """Same-shaped matrices of one group, in param order, stepped together (SPEC "Blocks").

    Each entry of a matrix's state (the moment and, unless in the full space, the
    frame) is one `[b, ...]` buffer, allocated with the
    first state, and a matrix's state holds views into it, so the step reads
    and writes the block's state in place, with no stacking copy."""

    params: list[tuple[Tensor, int | None]]
    """`(param, None)` for a 2D matrix, `(param, i)` for slice `i` of a 3D stack: indexing at step time
    follows `param.data` replacement and keeps the live `nn.Parameter` for diagnostics."""
    side: str
    """The resolved side, `left` or `right`."""
    rank: int
    full: bool
    """The full space: no frame, the moment the whole oriented matrix's (SPEC "Coordinates")."""
    buffers: dict[str, Tensor] = field(default_factory=dict)
    indices: dict[tuple[int, ...], Tensor] = field(default_factory=dict)
    """Device index tensors for steps that reach only some members, made once per subset."""
    pointers: dict[tuple[int, ...], Tensor] = field(default_factory=dict)
    """The CUDA write's tables of weight addresses, made once per set of addresses."""

    def slice(self, member: int) -> Tensor:
        param, idx = self.params[member]
        return param if idx is None else param[idx]

    def index(self, members: list[int]) -> slice | Tensor | None:
        """`None` for the whole block, a `slice` for a contiguous sub-range (both zero-copy
        views into buffers), or a cached index tensor for scattered subsets."""

        if len(members) == len(self.params):
            return None
        first, last = members[0], members[-1]
        if last - first + 1 == len(members) and all(m == first + i for i, m in enumerate(members)):
            return slice(first, last + 1)
        key = tuple(members)
        if key not in self.indices:
            self.indices[key] = torch.tensor(members, device=self.params[0][0].device)
        return self.indices[key]

    def pointer_table(self, params: list[Tensor]) -> Tensor:
        key = tuple(param.data_ptr() for param in params)
        if key not in self.pointers:
            self.pointers[key] = torch.tensor(key, dtype=torch.int64, device=params[0].device)
        return self.pointers[key]

    def take(self, name: str, index: slice | Tensor | None) -> Tensor:
        buffer = self.buffers[name]
        return buffer if index is None else buffer[index]

    def put(self, name: str, index: slice | Tensor | None, value: Tensor) -> None:
        buffer = self.buffers[name]
        if index is None or isinstance(index, slice):
            (buffer if index is None else buffer[index]).copy_(value)
        else:
            buffer[index] = value.to(buffer.dtype)

    def put_rounded(self, name: str, index: slice | Tensor | None, value: Tensor) -> None:
        """`round_into` the block's buffer, stochastically for bf16."""

        buffer = self.buffers[name]
        if index is None or isinstance(index, slice):
            round_into(buffer if index is None else buffer[index], value)
        else:
            rounded = buffer.new_empty(value.shape)
            round_into(rounded, value)
            buffer[index] = rounded


class UsuiTrack(Optimizer):
    """Optimizer for 2D weights (`[m, n]`) and stacked 3D weights (`[k, m, n]`, stepped
    as `k` independent `[m, n]` matrices) that are shared linear maps.

    Biases, norms, embeddings and other lookup tables go to a separate
    optimizer (README, "Use"). Per matrix it keeps a frame `[d, r]` and a
    moment `[other, r]` in the parameter's dtype; a matrix in its full space
    keeps its moment alone.

    `release_matrix_grads` consumes each matrix gradient in a backward hook
    as soon as it is complete and frees it, rather than holding every gradient
    until `step()`. Because both `Z = G_o Q` and `A = G_o^T M` are linear in
    `G`, multiple micro-batch backwards accumulate into the pending rank-sized
    buffers identically to summing `G`.

    A param group's `step_rule` is `"trust"` (default): `lr` is the relative
    step, against `||W||`. `"fixed"` sizes the step by the matrix's shape
    instead, so a zero-initialized matrix moves (SPEC step 5); a zero matrix under
    `"trust"` would never move and is refused.

    Each tracked matrix draws a random orthonormal frame on its device when its
    group is added, so place the model first (SPEC "Frame initialization").

    A param group's `norm_bounds` is `(low, high)`, absolute Frobenius norms
    for each `[m, n]` matrix (per slice for a 3D `[k, m, n]` stack), either side
    `None` for open; the default `(None, None)` bounds nothing. After each write
    the norm is clamped into the bounds; `low == high` pins it (SPEC step 5).
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        lr: float = 4e-5,
        beta: float = 0.95,
        rank_fraction: float = 0.05,
        side: str = "right",
        release_matrix_grads: bool = False,
        diagnostics: bool = False,
    ) -> None:
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not 0 <= beta < 1:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if rank_fraction <= 0:
            raise ValueError(f"rank_fraction must be positive, got {rank_fraction}")
        self.release_matrix_grads = release_matrix_grads
        self.diagnostics: Diagnostics | None = Diagnostics() if diagnostics else None
        self._pending: dict[Tensor, Prepared] = {}
        self._group_of: dict[Tensor, dict] = {}
        self._block_of: dict[Tensor, tuple[Block, int, int]] = {}
        self._bounds: list | None = None
        self._frame_generators: dict[torch.device, torch.Generator] = {}
        owner = weakref.ref(self)

        def release(param: Tensor) -> None:
            optimizer = owner()
            if optimizer is not None:
                optimizer._prepare(param)

        self._release_hook = release
        defaults = dict(lr=lr, beta=beta, rank_fraction=rank_fraction, side=side, step_rule="trust", norm_bounds=(None, None))
        super().__init__(params, defaults)
        self.register_load_state_dict_post_hook(self._after_load, prepend=True)

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        problem = next((f"shape {tuple(p.shape)}" for p in group["params"] if p.ndim not in (2, 3) or 0 in p.shape), None)
        if problem is None:
            problem = next((f"3D stack of {p.shape[0]} matrices, above CUDA grid limit {BLOCK_MEMBERS}"
                            for p in group["params"] if p.ndim == 3 and p.shape[0] > BLOCK_MEMBERS), None)
        if problem is None:
            problem = next(("float64 on CUDA, which the CUDA write kernel does not support"
                            for p in group["params"] if p.is_cuda and p.dtype is torch.float64), None)
        if group["side"] not in frame.SIDES:
            problem = f"side {group['side']!r}, not one of {frame.SIDES}"
        if group["step_rule"] not in STEP_RULES:
            problem = f"step_rule {group['step_rule']!r}, not one of {STEP_RULES}"
        if not _valid_bounds(group["norm_bounds"]):
            problem = f"norm_bounds {group['norm_bounds']!r}, not (low, high) with each positive or None and low <= high"
        if problem is None and group["step_rule"] == "trust" and _holds_a_zero_matrix(group["params"]):
            problem = "a zero matrix under step_rule 'trust', which never moves; 'fixed' moves it"
        if problem is not None:
            self.param_groups.pop()
            raise ValueError(f"UsuiTrack takes 2D matrix (or stacked 3D) parameters with a valid side, step_rule and norm_bounds; got {problem}")
        group["norm_bounds"] = tuple(group["norm_bounds"])
        for param in group["params"]:
            self._group_of[param] = group
            if not param.is_meta and not self._is_full(param, group):
                self._hold_frame(param, self._draw_frame(param, group))
            if self.release_matrix_grads and param.requires_grad:
                param.register_post_accumulate_grad_hook(self._release_hook)

    @staticmethod
    def _is_full(param: Tensor, group: dict) -> bool:
        shape = _matrix_shape(param)
        return frame.is_full(shape, frame.rank(shape, group["rank_fraction"]))

    def _draw_frame(self, param: Tensor, group: dict) -> Tensor:
        # One private generator per device, so the draws follow the param order
        # and training's random stream never shifts.
        if param.device not in self._frame_generators:
            self._frame_generators[param.device] = torch.Generator(param.device).manual_seed(0)
        shape = _matrix_shape(param)
        rank = frame.rank(shape, group["rank_fraction"])
        side = frame.resolve_side(shape, group["side"], rank)
        length = shape[1] if side == "right" else shape[0]
        gen = self._frame_generators[param.device]
        if param.ndim == 2:
            return frame.draw(length, rank, gen, param.dtype)
        return torch.stack([frame.draw(length, rank, gen, param.dtype) for _ in range(param.shape[0])])

    def _form_blocks(self, group: dict) -> None:
        """Split a group into blocks: one per side and shape (and device, dtype), in
        param order, a new one each time the open one's work would pass `BLOCK_BYTES` or
        its members `BLOCK_MEMBERS`. A 3D `[k, m, n]` parameter contributes its `k`
        contiguous `[m, n]` slices together, so its state stays one view into the block.
        Formed at the group's first frame, so side and rank are read when they first matter."""

        open_blocks: dict[tuple, Block] = {}
        for param in group["params"]:
            shape = _matrix_shape(param)
            count = 1 if param.ndim == 2 else param.shape[0]
            rank = frame.rank(shape, group["rank_fraction"])
            side = frame.resolve_side(shape, group["side"], rank)
            key = (param.device, param.dtype, side, tuple(shape))
            block = open_blocks.get(key)
            if block is None or len(block.params) + count > BLOCK_MEMBERS or (len(block.params) + count) * _work_bytes(param, rank) > BLOCK_BYTES:
                block = open_blocks[key] = Block([], side, rank, frame.is_full(shape, rank))
            self._block_of[param] = (block, len(block.params), count)
            if param.ndim == 2:
                block.params.append((param, None))
            else:
                block.params.extend((param, i) for i in range(count))

    def _hold_frame(self, param: Tensor, value: Tensor) -> Tensor:
        """Store a matrix's first frame and bind its state; the moment starts at zero.
        Returns the stored frame."""

        state = self._bind_state(param)
        state["frame"].copy_(value)
        return state["frame"]

    def _bind_state(self, param: Tensor) -> dict:
        """Bind a matrix's state to its block's buffers, allocating them zeroed at the block's
        first; a matrix in its full space binds at its first step, holding no frame."""

        if param not in self._block_of:
            self._form_blocks(self._group_of[param])
        block, start, count = self._block_of[param]
        if not block.buffers:
            total = len(block.params)
            sample = block.slice(0)
            other, length = frame.orient(sample, block.side).shape
            device, dtype = sample.device, sample.dtype
            block.buffers = {"moment": torch.zeros(total, other, block.rank, device=device, dtype=dtype)}
            if not block.full:
                block.buffers["frame"] = torch.zeros(total, length, block.rank, device=device, dtype=dtype)
                block.buffers["ema_weight"] = torch.zeros(total, device=device, dtype=torch.float32)
        state = self.state[param]
        slot = start if param.ndim == 2 else slice(start, start + count)
        for name, buffer in block.buffers.items():
            state[name] = buffer[slot]
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        self._bounds = [group["norm_bounds"] for group in self.param_groups]
        try:
            super().load_state_dict(state_dict)
        finally:
            self._bounds = None

    def _after_load(self, _optimizer: Optimizer) -> None:
        self._pending.clear()
        # `norm_bounds` is configuration, not state: keep the configured bounds on load.
        for group, bounds in zip(self.param_groups, self._bounds, strict=True):
            group["norm_bounds"] = bounds
        # torch rebuilds the group dicts, so re-point the index at the live ones.
        self._group_of = {param: group for group in self.param_groups for param in group["params"]}
        # The loaded state is packed into fresh blocks.
        self._block_of = {}
        for group in self.param_groups:
            for param in group["params"]:
                loaded = dict(self.state[param])
                if "moment" not in loaded:
                    continue
                if "frame" in loaded and self._is_full(param, group):
                    # Its moment is in the tracked frame's coordinates, not the full space's.
                    raise ValueError(f"UsuiTrack: the checkpoint tracks a frame for a {tuple(param.shape)} matrix that now steps in its full space; this optimizer is left half-loaded")
                if "frame" in loaded:
                    self._hold_frame(param, loaded["frame"])
                    if "ema_weight" in loaded:
                        self.state[param]["ema_weight"].copy_(loaded["ema_weight"])
                    else:
                        # Legacy checkpoint without ema_weight: treat non-zero loaded moments as warmed up.
                        warmed = (loaded["moment"].abs().amax(dim=(-2, -1)) > 0).to(torch.float32)
                        self.state[param]["ema_weight"].copy_(warmed)
                else:
                    self._bind_state(param)
                self.state[param]["moment"].copy_(loaded["moment"])
        # A tracked param the checkpoint holds no state for gets a fresh random frame.
        for group in self.param_groups:
            for param in group["params"]:
                if not param.is_meta and "frame" not in self.state[param] and not self._is_full(param, group):
                    self._hold_frame(param, self._draw_frame(param, group))

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A loop that bails out between backward and step (an OOM retry) may
        # call this with prepared work pending. Neither the moment nor the
        # frame has moved yet, so dropping it loses only those gradients.
        if self._pending:
            warnings.warn(
                f"UsuiTrack: zero_grad() dropped {len(self._pending)} prepared matrix gradients before step() applied them.",
                stacklevel=2,
            )
            self._pending.clear()
        super().zero_grad(set_to_none=set_to_none)

    def pop_diagnostics(self) -> dict[str, float]:
        """The reads since the last call, `usuitrack.diagnostics.READS` says how to
        read each; empty when diagnostics are off. Call on the logging cadence:
        this is the one device-to-host transfer."""

        if self.diagnostics is None:
            return {}
        return self.diagnostics.pop(param for group in self.param_groups for param in group["params"])

    def weight_reads(
        self,
        roles: Mapping[Tensor, str] | None = None,
        reference_norms: Mapping[Tensor, float] | None = None,
    ) -> dict[str, float]:
        """On-demand weight geometry over all tracked 2D matrices and 3D slices:
        Frobenius norm, ratio to `norm_bounds` ceiling or `reference_norms`,
        normalized stable rank, and exact Gram participation ratio (zero step cost)."""

        return _weight_reads(self.param_groups, roles=roles, reference_norms=reference_norms)

    @torch.no_grad()
    def _prepare(self, param: Tensor) -> None:
        """Phase one, SPEC steps 1-2: sanitize, project into the held frame, aim, free `G`.
        Multiple calls before `step()` accumulate into pending work (both `Z` and `A` are linear in `G`)."""

        grad = param.grad
        if grad.is_sparse:
            raise RuntimeError("UsuiTrack does not support sparse gradients")
        group = self._group_of[param]
        shape = _matrix_shape(param)
        rank = frame.rank(shape, group["rank_fraction"])
        grad = frame.orient(grad, frame.resolve_side(shape, group["side"], rank))
        raw_norm = torch.linalg.vector_norm(grad, dim=(-2, -1), dtype=torch.float32)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        state = self.state[param]
        if frame.is_full(shape, rank):
            # No frame: `Z` is the oriented gradient, and there is no aim to follow.
            projected, aim = grad, None
        else:
            projected, aim = frame.project_and_aim(grad, state["frame"], state["moment"])
        existing = self._pending.get(param)
        if existing is None:
            self._pending[param] = Prepared(projected, aim, raw_norm, exact_raw_norm=True)
        else:
            existing.projected.add_(projected)
            if existing.aim is not None and aim is not None:
                existing.aim.add_(aim)
            existing.raw_norm = existing.raw_norm + raw_norm
            existing.exact_raw_norm = False
        param.grad = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            parts: dict[tuple[Block, bool], list[tuple[int, int, Prepared]]] = {}
            for param in group["params"]:
                if param.grad is not None:
                    self._prepare(param)
                prepared = self._pending.pop(param, None)
                if prepared is not None:
                    if "moment" not in self.state[param]:
                        self._bind_state(param)
                    block, start, count = self._block_of[param]
                    parts.setdefault((block, prepared.exact_raw_norm), []).append((start, count, prepared))
            for key in list(parts):
                block, _exact_raw_norm = key
                self._step_block(group, block, parts.pop(key))
        if self.diagnostics is not None:
            self.diagnostics.step_end()
        return loss

    def _step_block(self, group: dict, block: Block, entries: list[tuple[int, int, Prepared]]) -> None:
        """Phase two for a block's members, batched: SPEC steps 3-7 (blend moment,
        polar direction, write weights, move frame, transport and commit moment).
        Oversized blocks (e.g. wide 3D MoE stacks) are chunked along the batch axis
        so transient VRAM stays bounded by `BLOCK_BYTES`."""

        total = sum(count for _start, count, _prepared in entries)
        limit = max(1, BLOCK_BYTES // max(_work_bytes(block.slice(0), block.rank), 1))
        if total <= limit:
            self._step_chunk(group, block, entries)
            return
        for chunk in _chunk_entries(entries, limit):
            self._step_chunk(group, block, chunk)

    def _step_chunk(self, group: dict, block: Block, entries: list[tuple[int, int, Prepared]]) -> None:
        members = [i for start, count, _prepared in entries for i in range(start, start + count)]
        prepared = [item for _start, _count, item in entries]
        index = block.index(members)
        slices = [block.slice(member) for member in members]
        owners = [block.params[member][0] for member in members]
        beta = group["beta"]
        moment, active = self._blend_moment(owners, block.take("moment", index), prepared, beta, block.full)
        frames = None if block.full else block.take("frame", index)
        direction = unit_polar(moment)
        self._write_weights(group, block, slices, owners, direction, frames)
        del direction
        # The weights were lifted through the held frames; only now do they move (SPEC steps 6-7).
        # Full-space matrices have no frame (`aim is None`) and skip frame motion.
        if prepared[0].aim is not None:
            ema_weight = beta * block.take("ema_weight", index) + (1.0 - beta) * active
            eta = frame.follow_eta(moment, ema_weight, beta, TRACKER_ETA, TRACKER_ETA_MAX)
            aims = _batch([item.aim for item in prepared], 2)
            moved = frame.follow(frames, aims, eta)
            del aims
            if self.diagnostics is not None:
                self.diagnostics.frame_move(owners, frames, moved)
            # SPEC step 7: the frame is stored, the moment follows its in-span
            # rotation, then is rounded once.
            block.put("frame", index, moved.frame)
            block.put("ema_weight", index, ema_weight)
            moment = moment @ moved.rotation
        block.put_rounded("moment", index, moment)

    def _blend_moment(self, params: list[Tensor], held: Tensor, prepared: list[Prepared], beta: float, full: bool) -> tuple[Tensor, Tensor]:
        """SPEC step 3: `M = beta M + (1 - beta) Z / ||Z||`, in fp32 until the commit.
        Returns `(moment, active)` where `active` (`[b]`, fp32) is `1` on nonzero projected gradients."""

        projected = _batch([item.projected for item in prepared], 2)
        need_diag = self.diagnostics is not None
        if held.is_cuda:
            from .write import blend_moment

            moment, projected_norm, cosine = blend_moment(held, projected, beta, need_cosine=need_diag)
        else:
            pf = projected.float()
            projected_norm = torch.linalg.vector_norm(pf, dim=(-2, -1))
            safe_norm = projected_norm.clamp_min(1e-12)
            before = held.float()
            cosine = None
            if need_diag:
                cosine = ((pf * before).sum(dim=(-2, -1)) / safe_norm) / torch.linalg.vector_norm(before, dim=(-2, -1)).clamp_min(1e-12)
            moment = before.mul(beta).addcmul_(pf, ((1.0 - beta) / safe_norm)[:, None, None])
        if need_diag:
            raw_norm = _batch([item.raw_norm for item in prepared], 0)
            self.diagnostics.gradient(params, projected_norm, raw_norm, exact_raw_norm=prepared[0].exact_raw_norm, full=full)
            self.diagnostics.moment(params, cosine, moment)
        return moment, (projected_norm > 0).float()

    def _write_weights(self, group: dict, block: Block, params: list[Tensor], owners: list[Tensor], direction: Tensor, frames: Tensor | None) -> None:
        """SPEC step 5: `W -= lr size lift(O)` for each member, norm-clamped and rounded once
        (`O` itself, oriented back, in the full space, `frames` `None`);
        on CUDA by the Triton write (`write.py`), elsewhere in eager PyTorch."""

        lr = group["lr"]
        fixed_scale = None
        if group["step_rule"] == "fixed":
            # Muon's aspect factor on the stored [out, in] shape, times the polar factor's norm.
            rows, cols = params[0].shape
            fixed_scale = lr * math.sqrt(max(1.0, rows / cols) * block.rank)
        bounds = group["norm_bounds"]
        if params[0].is_cuda:
            from .write import write_block

            scale = write_block(params, block.pointer_table(params), block.side, direction, frames, lr, fixed_scale, bounds)
        else:
            scale = _write_eager(block.side, params, direction, frames, lr, fixed_scale, bounds)
        if self.diagnostics is not None:
            # The lift is an isometry, so `||U|| = ||O|| lr size` without a pass over `W`.
            self.diagnostics.update(owners, torch.linalg.vector_norm(direction, dim=(-2, -1)) * scale)


def _write_eager(side: str, params: list[Tensor], direction: Tensor, frames: Tensor | None, lr: float,
                 fixed_scale: float | None, bounds: tuple) -> Tensor:
    """`write_block`'s maths without its kernel: the members are stacked, written, rounded and copied back."""

    lift = frame.orient(direction if frames is None else direction @ frames.float().mT, side)
    # One member is written in place; more are stacked, then copied back in one call.
    weights = params[0].unsqueeze(0) if len(params) == 1 else torch.stack(params)
    if fixed_scale is None:
        scale = lr * torch.linalg.vector_norm(weights, dim=(-2, -1), dtype=torch.float32)
    else:
        scale = torch.full((len(params),), fixed_scale, device=weights.device)
    written = weights.float() - scale[:, None, None] * lift
    if bounds != (None, None):
        # A zero write has no direction to lift along and stays zero.
        norm = torch.linalg.vector_norm(written, dim=(-2, -1), keepdim=True)
        written = written * (norm.clamp(*bounds) / norm.clamp_min(1e-12))
    round_into(weights, written)
    if len(params) > 1:
        torch._foreach_copy_(params, list(weights.unbind(0)))
    return scale


def _matrix_shape(param: Tensor) -> torch.Size:
    return param.shape[-2:]


def _batch(tensors: list[Tensor], item_ndim: int) -> Tensor:
    if len(tensors) == 1:
        tensor = tensors[0]
        return tensor.unsqueeze(0) if tensor.ndim == item_ndim else tensor
    return torch.cat([t.unsqueeze(0) if t.ndim == item_ndim else t for t in tensors], dim=0)


def _slice_prepared(item: Prepared, lo: int, hi: int) -> Prepared:
    return Prepared(
        item.projected[lo:hi],
        None if item.aim is None else item.aim[lo:hi],
        item.raw_norm[lo:hi],
        exact_raw_norm=item.exact_raw_norm,
    )


def _chunk_entries(entries: list[tuple[int, int, Prepared]], limit: int) -> list[list[tuple[int, int, Prepared]]]:
    """Split block entries into sub-chunks of at most `limit` matrix slices, slicing
    3D `Prepared` tensors as zero-copy views."""

    chunks: list[list[tuple[int, int, Prepared]]] = []
    current: list[tuple[int, int, Prepared]] = []
    used = 0
    for start, count, item in entries:
        offset = 0
        while offset < count:
            take = min(limit - used, count - offset)
            sub = item if take == count else _slice_prepared(item, offset, offset + take)
            current.append((start + offset, take, sub))
            offset += take
            used += take
            if used == limit:
                chunks.append(current)
                current, used = [], 0
    if current:
        chunks.append(current)
    return chunks


def _work_bytes(param: Tensor, rank: int) -> int:
    """A matrix slice's share of its block's transient: about four fp32 copies of its moment and
    frame, and off CUDA the eager write's stacked weight and its four fp32 temporaries (the
    lift, the decayed copy, the scaled lift, the result); the CUDA write holds none."""

    rows, cols = _matrix_shape(param)
    write = 0 if param.is_cuda else (param.element_size() + 16) * rows * cols
    return write + 16 * (rows + cols) * rank


def _holds_a_zero_matrix(params: list[Tensor]) -> bool:
    """One host read per device; a meta param has no values to check."""

    by_device: dict[torch.device, list[Tensor]] = {}
    for param in params:
        if not param.is_meta:
            by_device.setdefault(param.device, []).append(param)
    return any(bool((~torch.cat([param.flatten(-2).any(-1).reshape(-1) for param in members])).any())
               for members in by_device.values())


def _valid_bounds(bounds) -> bool:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        return False
    low, high = bounds
    if any(side is not None and not (isinstance(side, (int, float)) and not isinstance(side, bool) and side > 0) for side in bounds):
        return False
    return low is None or high is None or low <= high
