"""UsuiTrack: a tracked low-rank frame per matrix, a moment of unit projected
gradients inside it, and a step of the moment's polar factor at `lr` of the
weight's norm. `docs/SPEC.md` is the design; the step numbers below are its.
"""

from __future__ import annotations

import math
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import Tensor
from torch.optim import Optimizer

from . import frame
from .diagnostics import Diagnostics
from .polar import unit_polar
from .stochastic import round_into

# The frame moment's memory: `Y = beta Y + (1 - beta) a` (SPEC step 4).
TRACKER_BETA = 0.95

# How a param group sizes its write (SPEC step 8): against the weight's norm, or
# by the matrix's shape alone.
STEP_RULES = ("trust", "fixed")

# Where a param group's frames start (SPEC step 2): a range finder on the first
# gradient, or drawn at random when the group is added.
FRAME_INITS = ("range_finder", "random")

# A block's transient cap (SPEC "Blocks"): same-shaped matrices step together
# until their batched work would pass it. Its trade of launches against peak on
# nanodit: FACTS on `lab`, "The CUDA write takes"; as a peak on Anima, unmeasured.
BLOCK_BYTES = 256 * 2**20
# The CUDA write launches one grid row per member, and a grid's third axis holds 65535.
BLOCK_MEMBERS = 65535


@dataclass
class Prepared:
    """Phase one's output for one matrix: what `step()` needs once `G` is freed."""

    projected: Tensor
    """`Z = G Q`, oriented `[other, r]`, in the gradient's dtype."""
    projected_norm: Tensor
    """`||Z||_F`, fp32, of the sanitized `Z`: taken once, for the blend and the reads."""
    aim: Tensor | None
    """The normalized action `[d, r]`, fp32; `None` on the step that fits the frame."""
    raw_norm: Tensor
    """`||G||_F` before sanitizing, fp32: non-finite iff the gradient was."""
    probed: bool = False
    """`raw_norm` is Molegrad's probe estimate, not the exact norm."""


@dataclass(eq=False)
class Block:
    """Same-shaped matrices of one group, in param order, stepped together (SPEC "Blocks").

    Each entry of a matrix's state (the moment and, unless in the full space, the
    frame, the frame's moment and its span) is one `[b, ...]` buffer, allocated with the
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

    def index(self, members: list[int]) -> Tensor | None:
        """`None` for the whole block, which then reads its buffers as they are."""

        if len(members) == len(self.params):
            return None
        key = tuple(members)
        if key not in self.indices:
            self.indices[key] = torch.tensor(members, device=self.params[0][0].device)
        return self.indices[key]

    def pointer_table(self, params: list[Tensor]) -> Tensor:
        key = tuple(param.data_ptr() for param in params)
        if key not in self.pointers:
            self.pointers[key] = torch.tensor(key, dtype=torch.int64, device=params[0].device)
        return self.pointers[key]

    def take(self, name: str, index: Tensor | None) -> Tensor:
        buffer = self.buffers[name]
        return buffer if index is None else buffer[index]

    def put(self, name: str, index: Tensor | None, value: Tensor) -> None:
        buffer = self.buffers[name]
        if index is None:
            buffer.copy_(value)
        else:
            buffer[index] = value.to(buffer.dtype)

    def put_rounded(self, name: str, index: Tensor | None, value: Tensor) -> None:
        """`round_into` the block's buffer, stochastically for bf16."""

        buffer = self.buffers[name]
        if index is None:
            round_into(buffer, value)
        else:
            rounded = buffer.new_empty(value.shape)
            round_into(rounded, value)
            buffer[index] = rounded


class UsuiTrack(Optimizer):
    """Optimizer for 2D weights (`[m, n]`) and stacked 3D weights (`[k, m, n]`, stepped
    as `k` independent `[m, n]` matrices) that are shared linear maps.

    Biases, norms, embeddings and other lookup tables go to a separate
    optimizer (README, "Use"). Per matrix it keeps a frame `[d, r]`, a
    moment `[other, r]` and the frame's moment, `[d, r]` in the parameter's
    dtype plus its in-span part `[r, r]` in fp32; a matrix in its full space
    keeps its moment alone.

    `release_matrix_grads` consumes each matrix gradient in a backward hook
    as soon as it is complete and frees it, rather than holding every gradient
    until `step()`. It takes exactly one backward per `step()`; gradient
    accumulation needs it off.

    A param group's `step_rule` is `"trust"` (default): `lr` is the relative
    step, against `||W||`. `"fixed"` sizes the step by the matrix's shape
    instead, so a zero-initialized matrix moves (SPEC step 8); a zero matrix under
    `"trust"` would never move and is refused.

    A param group's `frame_init` is `"range_finder"` (default): each frame is
    fitted to its matrix's first gradient. `"random"` draws the frames when the
    group is added, on each param's device, so the model is placed first; it is
    for pretraining from a zero-initialized output, whose first gradients carry
    no subspace (SPEC step 2).

    A param group's `norm_bounds` is `(low, high)`, absolute Frobenius norms
    for each `[m, n]` matrix (per slice for a 3D `[k, m, n]` stack), either side
    `None` for open; the default `(None, None)` bounds nothing. After each write
    the norm is clamped into the bounds; `low == high` pins it (SPEC step 8).
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        lr: float = 4e-5,
        beta: float = 0.95,
        weight_decay: float = 0.0,
        rank_fraction: float = 0.05,
        side: str = "right",
        release_matrix_grads: bool = False,
        diagnostics: bool = False,
    ) -> None:
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not 0 <= beta < 1:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
        if rank_fraction <= 0:
            raise ValueError(f"rank_fraction must be positive, got {rank_fraction}")
        self.release_matrix_grads = release_matrix_grads
        self.diagnostics: Diagnostics | None = Diagnostics() if diagnostics else None
        self._pending: dict[Tensor, Prepared] = {}
        self._group_of: dict[Tensor, dict] = {}
        self._block_of: dict[Tensor, tuple[Block, int, int]] = {}
        self._checkpoint: dict | None = None
        self._settings: list | None = None
        self._frame_generators: dict[torch.device, torch.Generator] = {}
        owner = weakref.ref(self)

        def release(param: Tensor) -> None:
            optimizer = owner()
            if optimizer is not None:
                optimizer._prepare(param)

        self._release_hook = release
        defaults = dict(lr=lr, beta=beta, weight_decay=weight_decay, rank_fraction=rank_fraction, side=side, step_rule="trust", frame_init="range_finder", norm_bounds=(None, None))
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
        if group["frame_init"] not in FRAME_INITS:
            problem = f"frame_init {group['frame_init']!r}, not one of {FRAME_INITS}"
        if not _valid_bounds(group["norm_bounds"]):
            problem = f"norm_bounds {group['norm_bounds']!r}, not (low, high) with each positive or None and low <= high"
        if problem is None and group["step_rule"] == "trust" and _holds_a_zero_matrix(group["params"]):
            problem = "a zero matrix under step_rule 'trust', which never moves; 'fixed' moves it"
        if problem is not None:
            self.param_groups.pop()
            raise ValueError(f"UsuiTrack takes 2D matrix (or stacked 3D) parameters with a valid side, step_rule, frame_init and norm_bounds; got {problem}")
        group["norm_bounds"] = tuple(group["norm_bounds"])
        for param in group["params"]:
            self._group_of[param] = group
            if group["frame_init"] == "random" and not self._is_full(param, group):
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
        """Store a matrix's first frame and bind its state; the frame's moment and the
        moment start at zero. Returns the stored frame."""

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
                block.buffers["frame_moment"] = torch.zeros(total, length, block.rank, device=device, dtype=dtype)
                # fp32: rounding `Y`'s large in-span part walks the frame (SPEC step 4).
                block.buffers["frame_moment_span"] = torch.zeros(total, block.rank, block.rank, device=device, dtype=torch.float32)
        state = self.state[param]
        slot = start if param.ndim == 2 else slice(start, start + count)
        for name, buffer in block.buffers.items():
            state[name] = buffer[slot]
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        # torch casts loaded state to the param's dtype, then runs the load post hooks,
        # Molegrad's among them; `_after_load` runs first and reads the fp32 entries from here.
        self._settings = [(group["step_rule"], group["frame_init"], group["norm_bounds"]) for group in self.param_groups]
        self._checkpoint = state_dict
        try:
            super().load_state_dict(state_dict)
        finally:
            self._checkpoint = self._settings = None

    def _after_load(self, _optimizer: Optimizer) -> None:
        self._pending.clear()
        # A checkpoint from before `step_rule` or `frame_init` carries groups without them; they keep the ones configured.
        # The bounds are always the configured ones: a checkpoint from before they were absolute holds
        # multiples of a matrix's first norm under the same key.
        for group, (rule, init, bounds) in zip(self.param_groups, self._settings, strict=True):
            group.setdefault("step_rule", rule)
            group.setdefault("frame_init", init)
            group["norm_bounds"] = bounds
        # torch rebuilds the group dicts, so re-point the index at the live ones.
        self._group_of = {param: group for group in self.param_groups for param in group["params"]}
        # The loaded state is packed into fresh blocks. The span is fp32 (SPEC step 4), so it
        # is taken again from the checkpoint, matched to params by order as torch matches them.
        self._block_of = {}
        indices = [index for group in self._checkpoint["param_groups"] for index in group["params"]]
        live = [param for group in self.param_groups for param in group["params"]]
        for index, param in zip(indices, live, strict=True):
            # `init_norm`, the reference of relative bounds, is no longer state.
            self.state[param].pop("init_norm", None)
            loaded = dict(self.state[param])
            if "moment" not in loaded:
                continue
            saved = self._checkpoint["state"].get(index, {})
            if "frame" in loaded and self._is_full(param, self._group_of[param]):
                # Its moment is in the tracked frame's coordinates, not the full space's.
                raise ValueError(f"UsuiTrack: the checkpoint tracks a frame for a {tuple(param.shape)} matrix that now steps in its full space; this optimizer is left half-loaded")
            if "frame" in loaded:
                self._hold_frame(param, loaded["frame"])
            else:
                self._bind_state(param)
            for name in ("frame_moment", "moment"):
                if name in loaded:
                    self.state[param][name].copy_(loaded[name])
            if "frame_moment_span" in saved:
                self.state[param]["frame_moment_span"].copy_(saved["frame_moment_span"])
        # A param the checkpoint holds no state for gets its drawn frame back, so it does not fit one.
        for group in self.param_groups:
            for param in group["params"]:
                if group["frame_init"] == "random" and "frame" not in self.state[param] and not self._is_full(param, group):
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

    @torch.no_grad()
    def _prepare(self, param: Tensor) -> None:
        """Phase one, SPEC steps 1-4: sanitize, project into the held frame, aim, free `G`."""

        if param in self._pending:
            raise RuntimeError(
                "UsuiTrack: a matrix received a second gradient before step(). "
                "release_matrix_grads takes one backward per step; accumulate gradients with it off."
            )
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
        elif "frame" not in state:
            held = self._hold_frame(param, frame.fit(grad, rank))
            projected, aim = grad @ held, None
        else:
            projected, aim = frame.project_and_aim(grad, state["frame"])
        self._pending[param] = Prepared(projected, torch.linalg.vector_norm(projected, dim=(-2, -1), dtype=torch.float32), aim, raw_norm)
        param.grad = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            # A block steps in one batched call per kind of phase-one work: the
            # matrices that fitted their frame this step hold it still.
            parts: dict[tuple[Block, bool, bool], list[tuple[int, int, Prepared]]] = {}
            for param in group["params"]:
                if param.grad is not None:
                    self._prepare(param)
                prepared = self._pending.pop(param, None)
                if prepared is not None:
                    if "moment" not in self.state[param]:
                        self._bind_state(param)
                    block, start, count = self._block_of[param]
                    parts.setdefault((block, prepared.aim is None, prepared.probed), []).append((start, count, prepared))
            for (block, _fitted, _probed), entries in parts.items():
                self._step_block(group, block, entries)
        if self.diagnostics is not None:
            self.diagnostics.step_end()
        return loss

    def _step_block(self, group: dict, block: Block, entries: list[tuple[int, int, Prepared]]) -> None:
        """Phase two for a block's members, batched: SPEC steps 5-8, then the frame
        moves and the moment is committed."""

        members = [i for start, count, _prepared in entries for i in range(start, start + count)]
        prepared = [item for _start, _count, item in entries]
        index = block.index(members)
        slices = [block.slice(member) for member in members]
        owners = [block.params[member][0] for member in members]
        moment = self._blend_moment(owners, block.take("moment", index), prepared, group["beta"], block.full)
        frames = None if block.full else block.take("frame", index)
        self._write_weights(group, block, slices, owners, unit_polar(moment), frames)
        # The weights were lifted through the held frames; only now do they move.
        # Matrices whose frame was fitted this step have no aim and hold still.
        if prepared[0].aim is not None:
            moved = self._follow(block, index, _batch([item.aim for item in prepared], 2))
            if self.diagnostics is not None:
                self.diagnostics.frame_move(owners, frames, moved)
            # SPEC step 6: the frame is stored, the moment follows its in-span
            # rotation, then is rounded once.
            block.put("frame", index, moved.frame)
            moment = moment @ moved.rotation
        block.put_rounded("moment", index, moment)

    def _follow(self, block: Block, index: Tensor | None, aims: Tensor) -> frame.Moved:
        """SPEC step 4: blend the aims into the frames' moment, commit it, and move each frame to `polar(Q + Y)`."""

        frames = block.take("frame", index)
        held = frames.float() @ block.take("frame_moment_span", index) + block.take("frame_moment", index).float()
        frame_moment = ((1.0 - TRACKER_BETA) * aims).add_(held, alpha=TRACKER_BETA)
        moved = frame.follow(frames, frame_moment)
        # Held against the new frame as stored: `Y = Q S + H`, `S` in fp32. `H` is small
        # where `Y`'s in-span part is large, so storing it rounds away only noise; each
        # update moves `H` by `1 - beta_f` of an aim, far above a bf16 half-ulp, so
        # round-to-nearest has no dead zone to lose a step in.
        new = moved.frame.float()
        span = new.mT @ frame_moment
        block.put("frame_moment_span", index, span)
        block.put("frame_moment", index, (frame_moment - new @ span).to(frames.dtype))
        return moved

    def _blend_moment(self, params: list[Tensor], held: Tensor, prepared: list[Prepared], beta: float, full: bool) -> Tensor:
        """SPEC step 5: `M = beta M + (1 - beta) Z / ||Z||`, in fp32 until the commit."""

        projected_norm = _batch([item.projected_norm for item in prepared], 0)
        unit = _batch([item.projected for item in prepared], 2).float() / projected_norm.clamp_min(1e-12)[:, None, None]
        before = held.float()
        moment = beta * before + (1.0 - beta) * unit
        if self.diagnostics is not None:
            raw_norm = _batch([item.raw_norm for item in prepared], 0)
            self.diagnostics.gradient(params, projected_norm, raw_norm, prepared[0].probed, full=full)
            self.diagnostics.moment(params, unit, before, moment, beta)
        return moment

    def _write_weights(self, group: dict, block: Block, params: list[Tensor], owners: list[Tensor], direction: Tensor, frames: Tensor | None) -> None:
        """SPEC step 8: `W -= lr size lift(O)` for each member, decay folded in, rounded once
        (`O` itself, oriented back, in the full space, `frames` `None`);
        on CUDA by the Triton write (`write.py`), elsewhere in eager PyTorch."""

        lr = group["lr"]
        decay = 1.0 - lr * group["weight_decay"]
        fixed_scale = None
        if group["step_rule"] == "fixed":
            # Muon's aspect factor on the stored [out, in] shape, times the polar factor's norm.
            rows, cols = params[0].shape
            fixed_scale = lr * math.sqrt(max(1.0, rows / cols) * block.rank)
        bounds = group["norm_bounds"]
        if params[0].is_cuda:
            from .write import write_block

            scale = write_block(params, block.pointer_table(params), block.side, direction, frames, decay, lr, fixed_scale, bounds)
        else:
            scale = _write_eager(block.side, params, direction, frames, decay, lr, fixed_scale, bounds)
        if self.diagnostics is not None:
            # The lift is an isometry, so `||U|| = ||O|| lr size` without a pass over `W`.
            self.diagnostics.update(owners, torch.linalg.vector_norm(direction, dim=(-2, -1)) * scale)


def _write_eager(side: str, params: list[Tensor], direction: Tensor, frames: Tensor | None, decay: float, lr: float,
                 fixed_scale: float | None, bounds: tuple) -> Tensor:
    """`write_block`'s maths without its kernel: the members are stacked, written, rounded and copied back."""

    lift = frame.orient(direction if frames is None else direction @ frames.float().mT, side)
    # One member is written in place; more are stacked, then copied back in one call.
    weights = params[0].unsqueeze(0) if len(params) == 1 else torch.stack(params)
    if fixed_scale is None:
        scale = lr * torch.linalg.vector_norm(weights, dim=(-2, -1), dtype=torch.float32)
    else:
        scale = torch.full((len(params),), fixed_scale, device=weights.device)
    written = weights.float() * decay - scale[:, None, None] * lift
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
    return torch.cat([t.unsqueeze(0) if t.ndim == item_ndim else t for t in tensors], dim=0)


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
