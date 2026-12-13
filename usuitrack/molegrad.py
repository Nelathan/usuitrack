"""Weight gradients without `G`: each tracked Linear, StackedLinear, or
GroupedLinear's backward returns `Z` and the exact persistence aim `G^T M`
from its input, output gradient, and held moment (`docs/SPEC.md`, "Molegrad").
"""

from __future__ import annotations

import collections
import math
import warnings
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from . import frame
from .optimizer import Prepared, UsuiTrack


class _Binding:
    """Shared projection state for one tracked matrix (2D Linear or 3D stack)."""

    __slots__ = ("weight", "right", "z", "action", "basis", "moment")

    def __init__(self, weight: Tensor, right: bool, z: Tensor, action: Tensor) -> None:
        self.weight = weight
        self.right = right
        self.z = z
        self.action = action
        self.basis: Tensor
        self.moment: Tensor


class _Projected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, binding: _Binding, z: Tensor, action: Tensor) -> Tensor:
        # The held frame and moment are read at backward, not saved here: a frame that
        # moves between this forward and its backward is the one `Z` must be taken in.
        ctx.save_for_backward(x, weight)
        ctx.binding = binding
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, weight = ctx.saved_tensors
        binding: _Binding = ctx.binding
        grad_x = grad @ weight if ctx.needs_input_grad[0] else None
        stream = x.reshape(-1, x.shape[-1])
        delta = grad.reshape(-1, grad.shape[-1])
        grad_bias = delta.sum(dim=0) if ctx.needs_input_grad[2] else None
        basis, moment = binding.basis, binding.moment
        # The persistence aim `G^T M` (right: `X^T (delta M)`, left: `delta^T (X M)`) is exact
        # and linear in `G`, so micro-batches accumulate to the full batch's aim without `G`.
        if binding.right:
            z = delta.mT @ (stream @ basis)
            action = stream.mT @ (delta @ moment)
        else:
            z = stream.mT @ (delta @ basis)
            action = delta.mT @ (stream @ moment)
        return grad_x, None, grad_bias, None, z, action.float()


def _stacked_forward(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    k, out_features, in_features = weight.shape
    y = F.linear(x, weight.reshape(k * out_features, in_features)).unflatten(-1, (k, out_features))
    return y + bias if bias is not None else y


class _ProjectedStacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, binding: _Binding, z: Tensor, action: Tensor) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.binding = binding
        return _stacked_forward(x, weight, bias)

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, weight = ctx.saved_tensors
        binding: _Binding = ctx.binding
        k, out_features, in_features = weight.shape
        stream = x.reshape(-1, in_features).contiguous()
        delta = grad.reshape(-1, k, out_features).contiguous()
        grad_x = (delta.reshape(-1, k * out_features) @ weight.reshape(k * out_features, in_features)).reshape(x.shape) if ctx.needs_input_grad[0] else None
        grad_bias = delta.sum(dim=0) if ctx.needs_input_grad[2] else None
        # Zero-copy broadcast of the shared input across the `k` slices keeps all four
        # projections as batched GEMMs without duplicating `X` in memory.
        xe = stream.unsqueeze(0).expand(k, -1, -1)
        dt = delta.transpose(0, 1)
        basis, moment = binding.basis, binding.moment
        if binding.right:
            z = torch.bmm(dt.mT, torch.bmm(xe, basis))
            action = torch.bmm(xe.mT, torch.bmm(dt, moment))
        else:
            z = torch.bmm(xe.mT, torch.bmm(dt, basis))
            action = torch.bmm(dt.mT, torch.bmm(xe, moment))
        return grad_x, None, grad_bias, None, z, action.float()


class _ProjectedGrouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, offs: Tensor, binding: _Binding, z: Tensor, action: Tensor) -> Tensor:
        x = x.contiguous()
        ctx.save_for_backward(x, weight, offs)
        ctx.binding = binding
        return F.grouped_mm(x, weight.mT, offs=offs)

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, weight, offs = ctx.saved_tensors
        binding: _Binding = ctx.binding
        # `F.grouped_mm` rejects zero-stride expanded grads (e.g. from `.sum().backward()`);
        # `.contiguous()` is a no-op for already-contiguous activations/grads.
        grad = grad.contiguous()
        grad_x = F.grouped_mm(grad, weight, offs=offs) if ctx.needs_input_grad[0] else None
        basis, moment = binding.basis, binding.moment
        if binding.right:
            z = F.grouped_mm(grad.mT, F.grouped_mm(x, basis, offs=offs), offs=offs)
            action = F.grouped_mm(x.mT, F.grouped_mm(grad, moment, offs=offs), offs=offs)
        else:
            z = F.grouped_mm(x.mT, F.grouped_mm(grad, basis, offs=offs), offs=offs)
            action = F.grouped_mm(grad.mT, F.grouped_mm(x, moment, offs=offs), offs=offs)
        return grad_x, None, None, None, z, action.float()


def _anchor(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
    """A leaf for a grad only: its value is never read, so it holds no storage."""
    return torch.zeros((), dtype=dtype, device=device).expand(shape).requires_grad_()


class StackedLinear(torch.nn.Module):
    """`num_stacks` independent linear maps over one shared input, stored as a
    single `[num_stacks, out_features, in_features]` 3D weight (e.g. QKV or
    SwiGLU gate/up). Each slice gets its own frame, polar map, and step radius
    in `UsuiTrack`, and `Molegrad` projects all slices without forming `G`."""

    def __init__(
        self,
        num_stacks: int,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if num_stacks <= 0 or in_features <= 0 or out_features <= 0:
            raise ValueError(f"StackedLinear dimensions must be positive, got {(num_stacks, in_features, out_features)}")
        self.num_stacks = num_stacks
        self.in_features = in_features
        self.out_features = out_features
        factory = {"device": device, "dtype": dtype}
        self.weight = torch.nn.Parameter(torch.empty((num_stacks, out_features, in_features), **factory))
        self.bias = torch.nn.Parameter(torch.empty((num_stacks, out_features), **factory)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Matches `nn.Linear`'s per-slice `kaiming_uniform_(a=sqrt(5))` without
        # triggering 3D conv fan-in scaling on the leading stack dimension.
        bound = 1.0 / math.sqrt(self.in_features)
        torch.nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return _stacked_forward(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"num_stacks={self.num_stacks}, in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None}"
        )


class GroupedLinear(torch.nn.Module):
    """`num_groups` independent linear maps dispatched over ragged token groups
    via `F.grouped_mm` (e.g. MoE experts `[E, out_features, in_features]`). No
    bias, matching PyTorch's differentiable `F.grouped_mm` contract."""

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if num_groups <= 0 or in_features <= 0 or out_features <= 0:
            raise ValueError(f"GroupedLinear dimensions must be positive, got {(num_groups, in_features, out_features)}")
        self.num_groups = num_groups
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty((num_groups, out_features, in_features), device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        torch.nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor, offs: Tensor) -> Tensor:
        return F.grouped_mm(x, self.weight.mT, offs=offs)

    def extra_repr(self) -> str:
        return f"num_groups={self.num_groups}, in_features={self.in_features}, out_features={self.out_features}"


class _MoleMixin:
    _binding: _Binding

    @property
    def basis(self) -> Tensor:
        return self._binding.basis


class MoleLinear(_MoleMixin, torch.nn.Linear):
    """A tracked Linear whose weight gradient arrives projected; `Molegrad` swaps
    every tracked (subspace) Linear's class to this."""

    def forward(self, x: Tensor) -> Tensor:
        if not torch.is_grad_enabled():
            return F.linear(x, self.weight, self.bias)
        b = self._binding
        return _Projected.apply(x, self.weight, self.bias, b, b.z, b.action)


class MoleStackedLinear(_MoleMixin, StackedLinear):
    """A tracked `StackedLinear` whose weight gradient arrives projected."""

    def forward(self, x: Tensor) -> Tensor:
        if not torch.is_grad_enabled():
            return _stacked_forward(x, self.weight, self.bias)
        b = self._binding
        return _ProjectedStacked.apply(x, self.weight, self.bias, b, b.z, b.action)


class MoleGroupedLinear(_MoleMixin, GroupedLinear):
    """A tracked `GroupedLinear` whose weight gradient arrives projected."""

    def forward(self, x: Tensor, offs: Tensor) -> Tensor:
        if not torch.is_grad_enabled():
            return F.grouped_mm(x, self.weight.mT, offs=offs)
        b = self._binding
        return _ProjectedGrouped.apply(x, self.weight, offs, b, b.z, b.action)


_SWAPPABLE: tuple[tuple[type[torch.nn.Module], type[torch.nn.Module]], ...] = (
    (torch.nn.Linear, MoleLinear),
    (StackedLinear, MoleStackedLinear),
    (GroupedLinear, MoleGroupedLinear),
)


class Molegrad:
    """Trains `optimizer`'s tracked (subspace) matrices from projections, never forming `G`;
    build it after the optimizer, before the first backward. Full-space matrices have no
    subspace to project into and stay on PyTorch autograd.

    Plain `nn.Linear`, `StackedLinear`, and `GroupedLinear` modules are wrapped
    automatically. Existing models holding raw 3D `[k, out, in]` `nn.Parameter`s
    (such as pretrained HF MoE checkpoints whose `state_dict` keys must stay intact)
    can pass those parameters via `custom=` and invoke `mole.stacked_linear(...)` or
    `mole.grouped_linear(...)` in `forward`."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: UsuiTrack,
        *,
        custom: Iterable[Tensor] = (),
    ) -> None:
        self.optimizer = optimizer
        groups = {param: group for group in optimizer.param_groups for param in group["params"]}
        self._bindings: dict[Tensor, _Binding] = {}
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("Molegrad: the projected gradients are not all-reduced across processes")
        custom_params = list(custom)
        custom_set = set(custom_params)
        for param in custom_params:
            if param not in groups:
                raise ValueError("Molegrad: custom parameter is not managed by the optimizer")
            if param.ndim != 3:
                raise ValueError(f"Molegrad: custom parameter must be a 3D stack, got shape {tuple(param.shape)}")
        owners: dict[Tensor, list[tuple[str, torch.nn.Module]]] = collections.defaultdict(list)
        for name, module in model.named_modules():
            for param in module.parameters(recurse=False):
                owners[param].append((name, module))
        for param in groups:
            if len(owners[param]) > 1:
                (name, _module), (other, _other_module) = owners[param][:2]
                raise ValueError(f"{name}: its weight is shared with {other}, which would get no gradient")
            for name, module in owners[param]:
                if isinstance(module, torch.nn.Embedding):
                    raise ValueError(f"{name}: Embedding is a lookup table, not a linear map; pass it to the fallback optimizer")
                if isinstance(module, StackedLinear) and module.bias is param:
                    raise ValueError(f"{name}.bias: bias is not a linear map; pass it to the fallback optimizer")
                if param in custom_set and isinstance(module, (torch.nn.Linear, StackedLinear, GroupedLinear)) and module.weight is param:
                    raise ValueError(f"{name}: {type(module).__name__} is wrapped automatically; do not pass its weight in custom=")
        for param in list(groups):
            group = groups[param]
            shape = param.shape[-2:]
            # Frozen parameters never receive gradients on the G path, so leave them unwrapped.
            if not param.requires_grad:
                groups.pop(param)
                continue
            # Molegrad is for subspace-tracked matrices only: a full-space matrix always forms `G`,
            # so it stays on standard PyTorch autograd (whether Linear or a stacked 3D parameter).
            if frame.is_full(shape, frame.rank(shape, group["rank_fraction"])):
                groups.pop(param)
                continue
            if param in custom_set:
                self._bind_param(param, groups.pop(param))
                continue
            for name, module in owners[param]:
                for base_cls, mole_cls in _SWAPPABLE:
                    if isinstance(module, base_cls) and module.weight is param:
                        if type(module) is not base_cls:
                            raise ValueError(f"{name}: {type(module).__name__} has its own forward, which projecting would replace")
                        module.__class__ = mole_cls
                        module._binding = self._bind_param(param, groups.pop(param))
                        break
        if groups:
            raise ValueError(
                f"Molegrad: {len(groups)} tracked matrices are not Linears, StackedLinears, "
                "GroupedLinears, or bound custom 3D parameters and would still form G"
            )
        optimizer.register_load_state_dict_post_hook(self._after_load)
        optimizer.register_step_pre_hook(self._before_step)
        # torch has no zero_grad hook, so the optimizer's own is wrapped.
        self._zero_grad = optimizer.zero_grad
        optimizer.zero_grad = self._discard_then_zero_grad

    def stacked_linear(self, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        """Functional shared-input 3D linear (`[..., in] -> [..., k, out]`). Projects
        when `weight` is tracked under this `Molegrad`, and falls back to plain autograd
        when `weight` is full-space or grad is disabled."""
        binding = self._bindings.get(weight) if torch.is_grad_enabled() else None
        if binding is None:
            return _stacked_forward(x, weight, bias)
        return _ProjectedStacked.apply(x, weight, bias, binding, binding.z, binding.action)

    def grouped_linear(self, x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
        """Functional ragged 3D linear (`F.grouped_mm`, `[T, in] -> [T, out]`). Projects
        when `weight` is tracked under this `Molegrad`, and falls back to plain autograd
        when `weight` is full-space or grad is disabled."""
        binding = self._bindings.get(weight) if torch.is_grad_enabled() else None
        if binding is None:
            return F.grouped_mm(x, weight.mT, offs=offs)
        return _ProjectedGrouped.apply(x, weight, offs, binding, binding.z, binding.action)

    def _before_step(self, optimizer: UsuiTrack, args: tuple, kwargs: dict) -> None:
        # `args` starts with the optimizer itself.
        closure = args[1] if len(args) > 1 else kwargs.get("closure")
        if closure is not None:
            raise ValueError("Molegrad: a closure's backward would run after step() collected the gradients; call backward() before step()")
        self.prepare()

    def _after_load(self, optimizer: UsuiTrack) -> None:
        self._discard()
        self._bind()

    def _discard_then_zero_grad(self, set_to_none: bool = True) -> None:
        dropped = self._discard()
        if dropped:
            warnings.warn(f"Molegrad: zero_grad() dropped the projected gradients of {dropped} matrices before step() applied them.", stacklevel=2)
        self._zero_grad(set_to_none)

    def _discard(self) -> int:
        """Drop leaves no step consumed."""

        dropped = 0
        for binding in self._bindings.values():
            dropped += binding.z.grad is not None
            binding.z.grad = binding.action.grad = None
        return dropped

    @torch.no_grad()
    def prepare(self) -> None:
        """Hand each projected matrix's accumulated leaves to the optimizer as
        its phase-one work. `step()` calls it; calling it earlier exposes the
        pending raw norms, and the step's own call is then a no-op."""

        for binding in self._bindings.values():
            if binding.z.grad is None:
                continue
            param = binding.weight
            if param in self.optimizer._pending:
                raise RuntimeError("Molegrad: a matrix was prepared twice before step()")
            z, action = binding.z.grad, binding.action.grad
            binding.z.grad = binding.action.grad = None
            # `z` comes from `X` and `delta`, so a non-finite stream makes its pre-sanitized
            # norm non-finite too; `grad_capture` is not reported without `G`.
            raw_norm = torch.linalg.vector_norm(z, dim=(-2, -1), dtype=torch.float32)
            z.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            action.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            self.optimizer._pending[param] = Prepared(z, action, raw_norm, exact_raw_norm=False)

    def _bind_param(self, weight: Tensor, group: dict) -> _Binding:
        shape = weight.shape[-2:]
        prefix = weight.shape[:-2]
        rank = frame.rank(shape, group["rank_fraction"])
        right = frame.resolve_side(shape, group["side"], rank) == "right"
        length, other = (shape[1], shape[0]) if right else (shape[0], shape[1])
        z = _anchor((*prefix, other, rank), weight.dtype, weight.device)
        action = _anchor((*prefix, length, rank), torch.float32, weight.device)
        weight.requires_grad_(False)
        binding = _Binding(weight, right, z, action)
        self._bindings[weight] = binding
        self._bind_one(binding)
        return binding

    def _bind(self) -> None:
        for binding in self._bindings.values():
            self._bind_one(binding)

    def _bind_one(self, binding: _Binding) -> None:
        """The frame, moment, and group settings live in optimizer state, which a load replaces."""

        weight = binding.weight
        state = self.optimizer.state[weight]
        group = self.optimizer._group_of[weight]
        shape = weight.shape[-2:]
        prefix = weight.shape[:-2]
        rank = frame.rank(shape, group["rank_fraction"])
        right = frame.resolve_side(shape, group["side"], rank) == "right"
        length, other = (shape[1], shape[0]) if right else (shape[0], shape[1])
        z_shape = (*prefix, other, rank)
        action_shape = (*prefix, length, rank)
        binding.right = right
        if binding.z.shape != z_shape:
            binding.z = _anchor(z_shape, weight.dtype, weight.device)
        if binding.action.shape != action_shape:
            binding.action = _anchor(action_shape, torch.float32, weight.device)
        binding.basis, binding.moment = state["frame"], state["moment"]
