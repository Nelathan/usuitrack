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
from .polar import ieee_fp32, unit_polar
from .stochastic import round_into

# The frame's Grassmann geodesic angle per step, in radians (SPEC step 6):
# base cruise angle at the moment's white-noise floor, and ceiling on coherent signal.
TRACKER_ETA = 0.07
TRACKER_ETA_MAX = 0.30

# A block's transient cap (SPEC "Blocks"): same-shaped matrices step together
# until their batched work would pass it.
BLOCK_BYTES = 256 * 2**20
# The CUDA write and Gram kernels launch members on grid axis 1, whose CUDA limit is 65535.
BLOCK_MEMBERS = 65535


@dataclass
class Prepared:
    """Phase one's output for one matrix: what `step()` needs once `G` is freed."""

    projected: Tensor
    """`Z = G Q`, oriented `[other, r]`, in the gradient's dtype."""
    aim: Tensor | None
    """The persistence action `G^T M` `[d, r]`, fp32; `None` in the full space."""
    raw_norm: Tensor
    """`||G||_F` before sanitizing when `exact_raw_norm`, else a pre-sanitized norm (finite iff the stream was finite), fp32."""
    exact_raw_norm: bool = True
    """`True` when `raw_norm` is exact `||G||_F` (single-backward `G` path), enabling `grad_capture`."""


@dataclass(eq=False)
class Block:
    """Same-shaped matrices of one group, in param order, stepped together (SPEC "Blocks").

    Each entry of a matrix's state (the moment and, unless in the full space, the
    frame, fp32 `ema_weight`, and fp32 `[r, r]` `alignment`) is one `[b, ...]`
    buffer, allocated with the first state, and a matrix's state holds views into
    it, so the step reads and writes the block's state in place, with no stacking
    copy."""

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
    optimizer (README, "Usage"). Per tracked matrix it keeps a frame `[d, r]`
    and a moment `[other, r]` in the parameter's dtype, plus a scalar fp32
    `ema_weight` and an `[r, r]` fp32 symmetric `alignment` matrix; a matrix in
    its full space keeps its moment alone.

    `release_matrix_grads` consumes each matrix gradient in a backward hook
    as soon as it is complete and frees it, rather than holding every gradient
    until `step()`. Because both `Z = G_o Q` and `A = G_o^T M` are linear in
    `G`, multiple micro-batch backwards accumulate into the pending rank-sized
    buffers identically to summing `G`.

    A param group's `max_norm` is `None` (default, fine-tuning) or a positive
    Frobenius ceiling `R` per `[m, n]` matrix (per slice for a 3D `[k, m, n]`
    stack, pretraining). When `max_norm` is `None`, each matrix steps by
    `lr * ||W||_F` (`lr` radians of its current norm) unbounded; a zero matrix
    would never move and is refused. When `max_norm` is set, each matrix steps
    by `lr * max_norm` (`lr` radians of the target ceiling, moving zero-init
    matrices cleanly and transitioning smoothly into `lr * ||W||_F` at the
    ceiling) and is radially capped at `||W||_F <= max_norm` after each write
    (SPEC step 5).

    Each tracked matrix draws a random orthonormal frame on its device when its
    group is added, so place the model first (SPEC "Frame initialization").
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        lr: float = 4e-5,
        beta: float = 0.95,
        rank_fraction: float = 0.05,
        side: str = "right",
        max_norm: float | None = None,
        release_matrix_grads: bool = False,
        diagnostics: bool = False,
    ) -> None:
        if not (math.isfinite(lr) and lr > 0):
            raise ValueError(f"lr must be positive and finite, got {lr}")
        if not (math.isfinite(beta) and 0 <= beta < 1):
            raise ValueError(f"beta must be finite and in [0, 1), got {beta}")
        if not (math.isfinite(rank_fraction) and rank_fraction > 0):
            raise ValueError(f"rank_fraction must be positive and finite, got {rank_fraction}")
        if not _valid_max_norm(max_norm):
            raise ValueError(f"max_norm must be a positive finite float or None, got {max_norm!r}")
        self.release_matrix_grads = release_matrix_grads
        self.diagnostics: Diagnostics | None = Diagnostics() if diagnostics else None
        self._pending: dict[Tensor, Prepared] = {}
        self._group_of: dict[Tensor, dict] = {}
        self._block_of: dict[Tensor, tuple[Block, int, int]] = {}
        self._max_norms: list[float | None] | None = None
        self._loaded_fp32: dict[Tensor, dict[str, Tensor]] | None = None
        self._frame_generators: dict[torch.device, torch.Generator] = {}
        owner = weakref.ref(self)

        def release(param: Tensor) -> None:
            optimizer = owner()
            if optimizer is not None:
                optimizer._prepare(param)

        self._release_hook = release
        defaults = dict(lr=lr, beta=beta, rank_fraction=rank_fraction, side=side, max_norm=max_norm)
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
            problem = next(("float64, which UsuiTrack does not support"
                            for p in group["params"] if p.dtype is torch.float64), None)
        if problem is None and not (math.isfinite(group["lr"]) and group["lr"] > 0):
            problem = f"lr {group['lr']!r}, not positive and finite"
        if problem is None and not (math.isfinite(group["beta"]) and 0 <= group["beta"] < 1):
            problem = f"beta {group['beta']!r}, not finite and in [0, 1)"
        if problem is None and not (math.isfinite(group["rank_fraction"]) and group["rank_fraction"] > 0):
            problem = f"rank_fraction {group['rank_fraction']!r}, not positive and finite"
        if problem is None and group["side"] not in frame.SIDES:
            problem = f"side {group['side']!r}, not one of {frame.SIDES}"
        if problem is None and not _valid_max_norm(group["max_norm"]):
            problem = f"max_norm {group['max_norm']!r}, not a positive finite float or None"
        if problem is None and group["max_norm"] is None and _holds_a_zero_matrix(group["params"]):
            problem = "a zero matrix with max_norm=None, which never moves; set max_norm to give it a target radius"
        if problem is not None:
            self.param_groups.pop()
            raise ValueError(f"UsuiTrack takes 2D matrix (or stacked 3D) parameters with a valid side and max_norm; got {problem}")
        if group["max_norm"] is not None:
            group["max_norm"] = float(group["max_norm"])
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
                block.buffers["alignment"] = torch.zeros(total, block.rank, block.rank, device=device, dtype=torch.float32)
        state = self.state[param]
        slot = start if param.ndim == 2 else slice(start, start + count)
        for name, buffer in block.buffers.items():
            state[name] = buffer[slot]
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        self._max_norms = [group["max_norm"] for group in self.param_groups]
        # PyTorch's `Optimizer.load_state_dict` casts every non-`step` float tensor in
        # `state` to `param.dtype`, which would quantize fp32 `ema_weight` and `alignment`
        # on bf16/fp16 models. Preserve their fp32 tensors keyed by live param for `_after_load`.
        fp32_state: dict[Tensor, dict[str, Tensor]] = {}
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        if len(saved_groups) == len(self.param_groups):
            for live_group, saved_group in zip(self.param_groups, saved_groups, strict=True):
                saved_params = saved_group.get("params", ())
                if len(live_group["params"]) != len(saved_params):
                    continue
                for param, pid in zip(live_group["params"], saved_params, strict=True):
                    entry = saved_state.get(pid)
                    if isinstance(entry, Mapping):
                        kept = {
                            k: entry[k]
                            for k in ("ema_weight", "alignment")
                            if k in entry and isinstance(entry[k], Tensor)
                        }
                        if kept:
                            fp32_state[param] = kept
        self._loaded_fp32 = fp32_state
        try:
            super().load_state_dict(state_dict)
        finally:
            self._max_norms = None
            self._loaded_fp32 = None

    def _after_load(self, _optimizer: Optimizer) -> None:
        self._pending.clear()
        # `max_norm` is configuration, not state: keep the configured ceiling on load.
        for group, max_norm in zip(self.param_groups, self._max_norms, strict=True):
            group["max_norm"] = max_norm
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
                if "frame" not in loaded and not self._is_full(param, group):
                    raise ValueError(f"UsuiTrack: the checkpoint has a full-space moment for a {tuple(param.shape)} matrix that is now subspace-tracked; this optimizer is left half-loaded")
                fp32 = self._loaded_fp32.get(param, {}) if self._loaded_fp32 is not None else {}
                if "frame" in loaded:
                    self._hold_frame(param, loaded["frame"])
                    if "ema_weight" in fp32 or "ema_weight" in loaded:
                        src = fp32["ema_weight"] if "ema_weight" in fp32 else loaded["ema_weight"]
                        self.state[param]["ema_weight"].copy_(src.to(device=param.device, dtype=torch.float32))
                    else:
                        # Legacy checkpoint without ema_weight: treat non-zero loaded moments as warmed up.
                        warmed = (loaded["moment"].abs().amax(dim=(-2, -1)) > 0).to(torch.float32)
                        self.state[param]["ema_weight"].copy_(warmed)
                    if "alignment" in fp32 or "alignment" in loaded:
                        src = fp32["alignment"] if "alignment" in fp32 else loaded["alignment"]
                        self.state[param]["alignment"].copy_(src.to(device=param.device, dtype=torch.float32))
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
        Frobenius norm, ratio to `max_norm` ceiling or `reference_norms`,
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
        held_moment = block.take("moment", index)
        projected = _batch([item.projected for item in prepared], 2)

        speed = None
        s_new = None
        projected_norm = None
        cosine = None
        if prepared[0].aim is not None:
            # Strictly lagged gate from S_{t-1} before observing Z_t; S_t updates from
            # sym((M_{t-1}/||M||)^T (Z_t/||Z||)) and rotates into Q_+ at step 7 (SPEC steps 6-7).
            s_prev = block.take("alignment", index)
            speed = frame.soft_gate(s_prev)
            mn = torch.linalg.vector_norm(held_moment, dim=(-2, -1), dtype=torch.float32)
            projected_norm = torch.linalg.vector_norm(projected, dim=(-2, -1), dtype=torch.float32)
            safe_mn = mn.clamp_min(1e-12)
            safe_zn = projected_norm.clamp_min(1e-12)
            with ieee_fp32():
                if (
                    held_moment.is_cuda
                    and held_moment.dtype in (torch.bfloat16, torch.float16)
                    and held_moment.dtype is projected.dtype
                ):
                    k = torch.bmm(held_moment.mT, projected, out_dtype=torch.float32)
                else:
                    k = held_moment.float().mT @ projected.float()
                if self.diagnostics is not None:
                    # tr(M^T Z) == <Z, M>, avoiding a second pass over `[b, p, r]` for cosine.
                    cosine = (k.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / safe_zn) / safe_mn
                # Sequential division avoids mn * zn overflow/underflow without extra [b, p, r] copies.
                k.div_(safe_mn[:, None, None]).div_(safe_zn[:, None, None])
                k_sym = 0.5 * (k + k.mT)
                del k
            has_both = (mn > 1e-12) & (projected_norm > 1e-12)
            s_new = torch.where(has_both[:, None, None], beta * s_prev + (1.0 - beta) * k_sym, s_prev)
            del k_sym

        moment, active = self._blend_moment(
            owners, held_moment, projected, prepared, beta, block.full,
            projected_norm=projected_norm, cosine=cosine,
        )
        del held_moment, projected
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
            moved = frame.follow(frames, aims, eta, speed=speed)
            del aims, speed
            if self.diagnostics is not None:
                self.diagnostics.frame_move(owners, frames, moved)
            # SPEC step 7: the frame is stored, the moment and alignment matrix
            # follow its in-span rotation, then the moment is rounded once.
            block.put("frame", index, moved.frame)
            block.put("ema_weight", index, ema_weight)
            moment = moment @ moved.rotation
            with ieee_fp32():
                s_rot = moved.rotation.mT @ s_new @ moved.rotation
                s_rot = 0.5 * (s_rot + s_rot.mT)
            block.put("alignment", index, s_rot)
        block.put_rounded("moment", index, moment)

    def _blend_moment(
        self,
        params: list[Tensor],
        held: Tensor,
        projected: Tensor,
        prepared: list[Prepared],
        beta: float,
        full: bool,
        *,
        projected_norm: Tensor | None = None,
        cosine: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """SPEC step 3: `M = beta M + (1 - beta) Z / ||Z||`, in fp32 until the commit.
        Returns `(moment, active)` where `active` (`[b]`, fp32) is `1` on nonzero projected gradients."""

        need_diag = self.diagnostics is not None
        need_cosine = need_diag and cosine is None
        if held.is_cuda:
            from .write import blend_moment

            moment, projected_norm, computed_cosine = blend_moment(
                held, projected, beta, need_cosine=need_cosine, projected_norm=projected_norm
            )
            if need_cosine:
                cosine = computed_cosine
        else:
            pf = projected.float()
            if projected_norm is None:
                projected_norm = torch.linalg.vector_norm(pf, dim=(-2, -1))
            safe_norm = projected_norm.clamp_min(1e-12)
            before = held.float()
            if need_cosine:
                cosine = ((pf * before).sum(dim=(-2, -1)) / safe_norm) / torch.linalg.vector_norm(before, dim=(-2, -1)).clamp_min(1e-12)
            moment = before.mul(beta).addcmul_(pf, ((1.0 - beta) / safe_norm)[:, None, None])
        if need_diag:
            raw_norm = _batch([item.raw_norm for item in prepared], 0)
            self.diagnostics.gradient(params, projected_norm, raw_norm, exact_raw_norm=prepared[0].exact_raw_norm, full=full)
            self.diagnostics.moment(params, cosine, moment)
        return moment, (projected_norm > 0).float()

    def _write_weights(self, group: dict, block: Block, params: list[Tensor], owners: list[Tensor], direction: Tensor, frames: Tensor | None) -> None:
        """SPEC step 5: `W -= lr * radius * lift(O)` for each member (`radius` is `max_norm` when set,
        else `||W||_F`), capped at `max_norm` and rounded once (`O` itself, oriented back, in the full space);
        on CUDA by the Triton write (`write.py`), elsewhere in eager PyTorch."""

        lr = group["lr"]
        max_norm = group["max_norm"]
        if params[0].is_cuda:
            from .write import write_block

            scale = write_block(params, block.pointer_table(params), block.side, direction, frames, lr, max_norm)
        else:
            scale = _write_eager(block.side, params, direction, frames, lr, max_norm)
        if self.diagnostics is not None:
            # The lift is an isometry, so `||U|| = ||O|| lr radius` without a pass over `W`.
            self.diagnostics.update(owners, torch.linalg.vector_norm(direction, dim=(-2, -1)) * scale)


def _write_eager(side: str, params: list[Tensor], direction: Tensor, frames: Tensor | None, lr: float,
                 max_norm: float | None) -> Tensor:
    """`write_block`'s maths without its kernel: the members are stacked, written, rounded and copied back."""

    lift = frame.orient(direction if frames is None else direction @ frames.float().mT, side)
    # One member is written in place; more are stacked, then copied back in one call.
    weights = params[0].unsqueeze(0) if len(params) == 1 else torch.stack(params)
    if max_norm is None:
        scale = lr * torch.linalg.vector_norm(weights, dim=(-2, -1), dtype=torch.float32)
    else:
        scale = torch.full((len(params),), lr * max_norm, device=weights.device, dtype=torch.float32)
    written = weights.float() - scale[:, None, None] * lift
    if max_norm is not None:
        norm = torch.linalg.vector_norm(written, dim=(-2, -1), keepdim=True)
        written = written * (norm.clamp(max=max_norm) / norm.clamp_min(1e-12))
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
    frame, and off CUDA the eager write's stacked weight and its fp32 temporaries (the lift,
    scaled lift, and result); the CUDA write holds none."""

    rows, cols = _matrix_shape(param)
    write = 0 if param.is_cuda else (param.element_size() + 16) * rows * cols
    return write + 16 * ((rows + cols) * rank + rank * rank)


def _holds_a_zero_matrix(params: list[Tensor]) -> bool:
    """One host read per device; a meta param has no values to check."""

    by_device: dict[torch.device, list[Tensor]] = {}
    for param in params:
        if not param.is_meta:
            by_device.setdefault(param.device, []).append(param)
    return any(bool((~torch.cat([param.flatten(-2).any(-1).reshape(-1) for param in members])).any())
               for members in by_device.values())


def _valid_max_norm(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0)
