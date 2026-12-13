"""Weight gradients without `G` (SPEC, "Molegrad")."""

import copy
import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from usuitrack import GroupedLinear, Molegrad, StackedLinear, UsuiTrack, frame
from usuitrack.molegrad import MoleGroupedLinear, MoleLinear, MoleStackedLinear

IN, HIDDEN, BATCH, TOKENS = 160, 320, 4, 32


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Linear(IN, HIDDEN, bias=False)
        self.w2 = torch.nn.Linear(HIDDEN, IN, bias=False)

    def forward(self, h):
        return checkpoint(lambda h: self.w2(torch.tanh(self.w1(h))), h, use_reentrant=False)


def _setup(seed=0, diagnostics=False):
    torch.manual_seed(seed)
    block = _Block()
    groups = [{"params": [block.w1.weight], "side": "right"}, {"params": [block.w2.weight], "side": "left"}]
    optimizer = UsuiTrack(groups, lr=1e-3, rank_fraction=0.1, diagnostics=diagnostics)
    return block, optimizer


def _batch(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, TOKENS, IN, generator=generator), torch.randn(BATCH, TOKENS, IN, generator=generator)


def _loss(block, batch):
    inputs, target = batch
    return (block(inputs) * target).sum()


def _projected_step_two(batches, diagnostics=True):
    """Step one, which fits the frames; then the leaves of step two's backwards."""

    block, optimizer = _setup(diagnostics=diagnostics)
    molegrad = Molegrad(block, optimizer)
    _loss(block, _batch(0)).backward()
    optimizer.step()
    for batch in batches:
        _loss(block, batch).backward()
    molegrad.prepare()
    return block, optimizer


def _gradients(block, batch):
    """The ordinary weight gradients of `block`'s weights on `batch`, oriented to each frame's side."""

    twin = _Block()
    twin.load_state_dict(block.state_dict())
    _loss(twin, batch).backward()
    return frame.orient(twin.w1.weight.grad, "right"), frame.orient(twin.w2.weight.grad, "left")


def _span(basis):
    return basis @ basis.mT


def test_step_one_is_the_optimizers_own_first_step():
    """At one micro-batch per step the fit comes from the step's whole `G`, and
    the weights after step one are the ordinary optimizer's."""

    block, optimizer = _setup()
    molegrad = Molegrad(block, optimizer)
    assert isinstance(block.w1, MoleLinear) and isinstance(block.w2, MoleLinear)
    assert not block.w1.weight.requires_grad
    twin, twin_optimizer = _setup()
    _loss(block, _batch(0)).backward()
    optimizer.step()
    _loss(twin, _batch(0)).backward()
    twin_optimizer.step()
    for module, twin_module in ((block.w1, twin.w1), (block.w2, twin.w2)):
        torch.testing.assert_close(_span(optimizer.state[module.weight]["frame"]), _span(twin_optimizer.state[twin_module.weight]["frame"]))
        torch.testing.assert_close(module.weight, twin_module.weight)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_narrow_linear_stays_on_autograd_and_steps_as_the_g_path(compiled):
    """In the full space there is no subspace to project into: Molegrad leaves
    narrow Linears unwrapped on PyTorch autograd, and three steps land where the
    ordinary optimizer's do. Both orientations: narrow output and narrow input."""

    def build():
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(IN, 32, bias=False), torch.nn.Tanh(), torch.nn.Linear(32, IN, bias=False))
        return model, UsuiTrack(model.parameters(), lr=1e-3, rank_fraction=0.1, side="right")

    model, optimizer = build()
    for weight in (model[0].weight, model[2].weight):
        assert frame.is_full(weight.shape, frame.rank(weight.shape, 0.1))
    Molegrad(model, optimizer)
    assert type(model[0]) is torch.nn.Linear and type(model[2]) is torch.nn.Linear
    assert model[0].weight.requires_grad and model[2].weight.requires_grad
    run = torch.compile(model, fullgraph=True) if compiled else model
    twin, twin_optimizer = build()
    for step in range(3):
        inputs, target = _batch(step)
        (run(inputs) * target).sum().backward()
        (twin(inputs) * target).sum().backward()
        optimizer.step()
        twin_optimizer.step()
    for weight, twin_weight in ((model[0].weight, twin[0].weight), (model[2].weight, twin[2].weight)):
        torch.testing.assert_close(weight, twin_weight)
        assert set(optimizer.state[weight]) == {"moment"}


def test_under_accumulation_the_first_step_sums_micro_batches_in_the_random_frame():
    first, second = _batch(1), _batch(2)
    block, optimizer = _setup()
    molegrad = Molegrad(block, optimizer)
    from_first = _gradients(block, first)
    from_second = _gradients(block, second)
    for batch in (first, second):
        _loss(block, batch).backward()
    molegrad.prepare()
    for module, grad_first, grad_second in zip((block.w1, block.w2), from_first, from_second, strict=True):
        basis = optimizer.state[module.weight]["frame"]
        prepared = optimizer._pending[module.weight]
        torch.testing.assert_close(prepared.projected, (grad_first + grad_second) @ basis, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(prepared.aim, torch.zeros_like(prepared.aim))


def test_projection_and_persistence_aim_are_exact_from_the_streams():
    block, optimizer = _projected_step_two([_batch(1)])
    # The ordinary gradient of the same weights on the same batch, oriented to each frame's side.
    grad_w1, grad_w2 = _gradients(block, _batch(1))
    for module, grad in ((block.w1, grad_w1), (block.w2, grad_w2)):
        prepared = optimizer._pending[module.weight]
        basis = optimizer.state[module.weight]["frame"]
        moment = optimizer.state[module.weight]["moment"]
        torch.testing.assert_close(prepared.projected, grad @ basis, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(prepared.aim, grad.float().mT @ moment.float(), rtol=1e-4, atol=1e-4)
        assert not prepared.exact_raw_norm
        assert torch.isfinite(prepared.raw_norm)


def test_molegrad_matches_the_g_path_across_steps_and_accumulation():
    """Because `A = G^T M` is exact from the streams and linear in `G`, Molegrad
    matches the ordinary `G` path across multiple steps and micro-batch accumulation."""

    block, optimizer = _setup()
    Molegrad(block, optimizer)
    twin, twin_optimizer = _setup()
    for step in range(4):
        batches = [_batch(2 * step)] if step == 0 else [_batch(2 * step), _batch(2 * step + 1)]
        for batch in batches:
            _loss(block, batch).backward()
            _loss(twin, batch).backward()
        optimizer.step()
        twin_optimizer.step()
        twin_optimizer.zero_grad()
    for module, twin_module in ((block.w1, twin.w1), (block.w2, twin.w2)):
        torch.testing.assert_close(module.weight, twin_module.weight, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(optimizer.state[module.weight]["frame"], twin_optimizer.state[twin_module.weight]["frame"], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(optimizer.state[module.weight]["moment"], twin_optimizer.state[twin_module.weight]["moment"], rtol=1e-4, atol=1e-4)


def test_micro_batches_accumulate_to_the_whole_batch():
    first, second = _batch(1), _batch(2)
    _block, split = _projected_step_two([first, second])
    whole = (torch.cat([first[0], second[0]]), torch.cat([first[1], second[1]]))
    _block, joined = _projected_step_two([whole])
    for param, prepared in split._pending.items():
        other = joined._pending[next(p for p in joined._pending if p.shape == param.shape)]
        torch.testing.assert_close(prepared.projected, other.projected)
        torch.testing.assert_close(prepared.aim, other.aim)
        torch.testing.assert_close(prepared.raw_norm, other.raw_norm)


def _train(block, optimizer, molegrad, steps):
    for step in steps:
        _loss(block, _batch(step)).backward()
        optimizer.step()


def test_a_resumed_run_continues_the_run_it_was_saved_from():
    block, optimizer = _setup()
    molegrad = Molegrad(block, optimizer)
    _train(block, optimizer, molegrad, range(3))
    weights, state = copy.deepcopy(block.state_dict()), copy.deepcopy(optimizer.state_dict())
    _train(block, optimizer, molegrad, range(3, 5))
    # Wrapped before the load, as a trainer resumes, and after it.
    for wrap_first in (True, False):
        resumed, resumed_optimizer = _setup(seed=1)
        resumed.load_state_dict(weights)
        if wrap_first:
            resumed_molegrad = Molegrad(resumed, resumed_optimizer)
        # A load shares tensors that already match, and steps turn frames in place.
        resumed_optimizer.load_state_dict(copy.deepcopy(state))
        if not wrap_first:
            resumed_molegrad = Molegrad(resumed, resumed_optimizer)
        _train(resumed, resumed_optimizer, resumed_molegrad, range(3, 5))
        for module, resumed_module in ((block.w1, resumed.w1), (block.w2, resumed.w2)):
            torch.testing.assert_close(resumed_optimizer.state[resumed_module.weight]["frame"], optimizer.state[module.weight]["frame"])
            torch.testing.assert_close(resumed_module.weight, module.weight)


def test_a_bias_gets_its_ordinary_gradient():
    torch.manual_seed(0)
    layer = torch.nn.Linear(IN, HIDDEN)
    twin = torch.nn.Linear(IN, HIDDEN)
    twin.load_state_dict(layer.state_dict())
    optimizer = UsuiTrack([layer.weight], lr=1e-3, rank_fraction=0.1)
    molegrad = Molegrad(layer, optimizer)
    inputs, _target = _batch(1)
    target = torch.randn(BATCH, TOKENS, HIDDEN)
    for module in (layer, twin):
        (module(inputs) * target).sum().backward()
    molegrad.prepare()
    torch.testing.assert_close(layer.bias.grad, twin.bias.grad)
    basis = optimizer.state[layer.weight]["frame"]
    # `delta^T (X Q)` against `(delta^T X) Q`: the same product in another order, equal up to fp32 rounding
    torch.testing.assert_close(optimizer._pending[layer.weight].projected, frame.orient(twin.weight.grad, "right") @ basis, rtol=1e-4, atol=1e-4)


def test_what_it_cannot_project_is_refused():
    class Custom(torch.nn.Linear):
        pass

    tied = torch.nn.Sequential(torch.nn.Linear(IN, IN, bias=False), torch.nn.Linear(IN, IN, bias=False))
    tied[1].weight = tied[0].weight
    tied_to_a_table = torch.nn.Sequential(torch.nn.Embedding(HIDDEN, IN), torch.nn.Linear(IN, HIDDEN, bias=False))
    tied_to_a_table[1].weight = tied_to_a_table[0].weight
    cases = {
        "own forward": torch.nn.Sequential(Custom(IN, HIDDEN, bias=False)),
        "shared": tied,
        "shared ": tied_to_a_table,
        "Embedding": torch.nn.Sequential(torch.nn.Embedding(HIDDEN, IN)),
        # Full-space Embedding (4096 x 64 has is_full=True at rank_fraction=0.1) must still be refused.
        "Embedding ": torch.nn.Sequential(torch.nn.Embedding(4096, 64)),
    }
    for match, model in cases.items():
        optimizer = UsuiTrack(model.parameters(), rank_fraction=0.1)
        with pytest.raises(ValueError, match=match.strip()):
            Molegrad(model, optimizer)


def test_a_closure_is_refused_and_none_is_no_closure():
    block, optimizer = _setup()
    Molegrad(block, optimizer)
    with pytest.raises(ValueError, match="closure"):
        optimizer.step(lambda: _loss(block, _batch(0)).backward())
    for step in (lambda: optimizer.step(None), lambda: optimizer.step(closure=None)):
        _loss(block, _batch(0)).backward()
        step()


def test_zero_grad_discards_an_unconsumed_backward():
    """A backward dropped by `zero_grad()` (an OOM retry, a skipped batch)
    leaves no trace in the next step."""

    runs = []
    for discard in (True, False):
        block, optimizer = _setup()
        Molegrad(block, optimizer)
        _loss(block, _batch(0)).backward()
        optimizer.step()
        if discard:
            _loss(block, _batch(1)).backward()
            with pytest.warns(UserWarning, match="dropped"):
                optimizer.zero_grad()
        _loss(block, _batch(2)).backward()
        optimizer.step()
        runs.append(block)
    torch.testing.assert_close(runs[0].state_dict(), runs[1].state_dict())


def test_a_linear_called_twice_in_one_backward_accumulates_cleanly():
    """With random frames drawn at build (no step-0 fit), calling the same tracked Linear
    multiple times in one forward/backward accumulates Z and A identically to the G path."""
    torch.manual_seed(0)
    layer = torch.nn.Linear(IN, IN, bias=False)
    twin = copy.deepcopy(layer)
    opt = UsuiTrack([layer.weight], lr=1e-3, rank_fraction=0.1)
    twin_opt = UsuiTrack([twin.weight], lr=1e-3, rank_fraction=0.1)
    Molegrad(layer, opt)
    for step in range(3):
        x = _batch(step)[0]
        layer(layer(x)).square().mean().backward()
        twin(twin(x)).square().mean().backward()
        opt.step()
        twin_opt.step()
        twin_opt.zero_grad()
    torch.testing.assert_close(layer.weight, twin.weight, rtol=1e-4, atol=1e-4)


def test_a_non_finite_first_gradient_fits_a_finite_frame():
    """One NaN row of `w2`'s gradient is sanitized and fitted; the NaN token
    poisons every entry of `w1`'s, which sanitizes to zero and fits an
    arbitrary frame."""

    block, optimizer = _setup()
    Molegrad(block, optimizer)
    inputs, target = _batch(0)
    target[0, 0, 0] = torch.nan
    (block(inputs) * target).sum().backward()
    optimizer.step()
    assert all(torch.isfinite(optimizer.state[module.weight]["frame"]).all() for module in (block.w1, block.w2))
    assert all(torch.isfinite(module.weight).all() for module in (block.w1, block.w2))


def test_matrices_of_two_dtypes_train_together():
    model = torch.nn.ModuleDict({"fp32": torch.nn.Linear(IN, HIDDEN, bias=False), "bf16": torch.nn.Linear(IN, HIDDEN, bias=False).bfloat16()})
    optimizer = UsuiTrack(model.parameters(), rank_fraction=0.1, diagnostics=True)
    Molegrad(model, optimizer)
    inputs = _batch(0)[0]
    (model["bf16"](inputs.bfloat16()).float().sum() + model["fp32"](inputs).sum()).backward()
    optimizer.step()


@pytest.mark.parametrize("compiled", [False, True])
def test_molegrad_flags_nonfinite_streams_without_probes(compiled):
    """Molegrad carries no probe sketch; it matches the G path across steps and
    still flags non-finite streams via `raw_norm` before sanitizing `Z`."""
    block, optimizer = _setup(diagnostics=True)
    mole = Molegrad(block, optimizer)
    run = torch.compile(block, fullgraph=True) if compiled else block
    twin, twin_optimizer = _setup(diagnostics=False)
    for step in range(3):
        batch = _batch(step)
        (run(batch[0]) * batch[1]).sum().backward()
        _loss(twin, batch).backward()
        optimizer.step()
        twin_optimizer.step()
        twin_optimizer.zero_grad()
    for module, twin_module in ((block.w1, twin.w1), (block.w2, twin.w2)):
        torch.testing.assert_close(module.weight, twin_module.weight, rtol=1e-4, atol=1e-4)
    drained = optimizer.pop_diagnostics()
    assert "grad_capture" not in drained
    assert drained["nonfinite_grads"] == 0.0
    # A non-finite stream still produces a non-finite `raw_norm` before sanitizing.
    inputs, target = _batch(9)
    target = target.clone()
    target[0, 0, 0] = torch.nan
    (run(inputs) * target).sum().backward()
    mole.prepare()
    assert all(not torch.isfinite(optimizer._pending[m.weight].raw_norm) for m in (block.w1, block.w2))
    optimizer.step()
    assert all(torch.isfinite(m.weight).all() for m in (block.w1, block.w2))
    assert optimizer.pop_diagnostics()["nonfinite_grads"] == 2.0


def test_training_runs_with_molegrad():
    block, optimizer = _setup()
    molegrad = Molegrad(block, optimizer)
    before = block.w1.weight.detach().clone()
    for step in range(5):
        for micro in range(2):
            _loss(block, _batch(2 * step + micro)).backward()
        optimizer.step()
    assert not torch.equal(block.w1.weight, before)
    assert all(torch.isfinite(p).all() for p in block.parameters())


def _zero_target_batch(seed):
    """A batch whose loss gradient is zero: every weight gradient is exactly zero."""

    inputs, target = _batch(seed)
    return inputs, torch.zeros_like(target)


def test_a_zero_first_gradient_fits_an_orthonormal_frame_and_moves_no_weight():
    """Zero first gradient leaves the random orthonormal frame intact and moves no weight."""

    block, optimizer = _setup()
    Molegrad(block, optimizer)
    before = copy.deepcopy(block.state_dict())
    _loss(block, _zero_target_batch(0)).backward()
    optimizer.step()
    for module in (block.w1, block.w2):
        basis = optimizer.state[module.weight]["frame"]
        torch.testing.assert_close(basis.mT @ basis, torch.eye(basis.shape[-1]), atol=1e-5, rtol=0)
        assert not module.basis.requires_grad
    torch.testing.assert_close(block.state_dict(), before, rtol=0, atol=0)


def test_under_accumulation_a_zero_micro_batch_adds_nothing():
    first, second = _batch(1), _zero_target_batch(2)
    block, optimizer = _setup()
    molegrad = Molegrad(block, optimizer)
    from_first = _gradients(block, first)
    for batch in (first, second):
        _loss(block, batch).backward()
    molegrad.prepare()
    for module, grad in zip((block.w1, block.w2), from_first, strict=True):
        basis = optimizer.state[module.weight]["frame"]
        prepared = optimizer._pending[module.weight]
        torch.testing.assert_close(prepared.projected, grad @ basis)
        torch.testing.assert_close(prepared.aim, torch.zeros_like(prepared.aim))


def test_a_zero_initialized_output_trains_from_random_frames():
    """The adaLN-zero setting: with the output Linear at zero, everything
    upstream has a zero gradient on step one. Random frames hold it still
    until the gradient arrives, and then it moves."""

    def backward(net, step):
        inputs, target = _batch(step)
        (net(inputs) * target).sum().backward()

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(IN, HIDDEN, bias=False), torch.nn.GELU(), torch.nn.Linear(HIDDEN, IN, bias=False))
    torch.nn.init.zeros_(model[2].weight)
    first, last = model[0].weight, model[2].weight
    groups = [{"params": [first]}, {"params": [last], "max_norm": math.sqrt(IN)}]
    optimizer = UsuiTrack(groups, lr=1e-2, rank_fraction=0.1)
    Molegrad(model, optimizer)
    frame_before, first_before = optimizer.state[first]["frame"].clone(), first.detach().clone()
    backward(model, 0)
    optimizer.step()
    assert torch.equal(first, first_before)
    # A zero aim leaves the frame's moment at zero; only Newton-Schulz and the retraction touch the frame.
    torch.testing.assert_close(optimizer.state[first]["frame"], frame_before, atol=1e-5, rtol=0)
    assert last.abs().max() > 0

    # First nonzero gradient moves `first` and populates its moment; the next step turns its frame.
    backward(model, 1)
    optimizer.step()
    assert not torch.equal(first, first_before)
    torch.testing.assert_close(optimizer.state[first]["frame"], frame_before, atol=1e-5, rtol=0)

    backward(model, 2)
    optimizer.step()
    assert (optimizer.state[first]["frame"] - frame_before).abs().max() > 1e-3


def test_a_projected_linear_compiles_whole_from_its_first_step():
    """Neither the fit nor the held frame branches on data, so the forward and
    the backward it traces compile without a graph break."""

    model = torch.nn.Sequential(torch.nn.Linear(IN, HIDDEN, bias=False), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, IN, bias=False))
    optimizer = UsuiTrack(model.parameters(), lr=1e-3, rank_fraction=0.1)
    Molegrad(model, optimizer)
    compiled = torch.compile(model, fullgraph=True)
    for step in range(3):
        inputs, target = _batch(step)
        (compiled(inputs) * target).sum().backward()
        optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_a_linear_that_first_trains_late_fits_beside_a_trained_one_of_its_block():
    """Same-shaped Linears share a block. One reached only from step 2 fits its frame in that
    backward, while the other's stored frame is saved in the same graph."""

    torch.manual_seed(0)
    early, late = torch.nn.Linear(IN, IN, bias=False), torch.nn.Linear(IN, IN, bias=False)
    optimizer = UsuiTrack([early.weight, late.weight], lr=1e-3, rank_fraction=0.1)
    Molegrad(torch.nn.ModuleList([early, late]), optimizer)
    inputs = torch.randn(BATCH, TOKENS, IN)
    early(inputs).square().sum().backward()
    optimizer.step()
    late(early(inputs)).square().sum().backward()
    optimizer.step()
    for module in (early, late):
        stored = optimizer.state[module.weight]["frame"]
        assert module.basis is stored
        torch.testing.assert_close(stored.mT @ stored, torch.eye(stored.shape[-1]), atol=1e-4, rtol=0)


class _Checkpointed(torch.nn.Sequential):
    def forward(self, h):
        return checkpoint(super().forward, h, use_reentrant=False)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_a_frame_moved_after_the_forward_is_the_one_its_backward_projects_on(compiled, checkpointed):
    """A frame that moves in place between the forward and its backward gives `Z = G Q`
    in the moved frame, checkpointed or not, compiled or not."""

    torch.manual_seed(0)
    kind = _Checkpointed if checkpointed else torch.nn.Sequential
    model = kind(torch.nn.Linear(IN, HIDDEN, bias=False), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, IN, bias=False))
    twin = copy.deepcopy(model)
    optimizer = UsuiTrack(model.parameters(), lr=1e-3, rank_fraction=0.1)
    molegrad = Molegrad(model, optimizer)
    run = torch.compile(model, fullgraph=True) if compiled else model
    inputs, target = _batch(0)
    (run(inputs) * target).sum().backward()
    optimizer.step()
    twin.load_state_dict(model.state_dict())
    inputs, target = _batch(1)
    loss = (run(inputs) * target).sum()
    moved = {}
    for weight in (model[0].weight, model[2].weight):
        held = optimizer.state[weight]["frame"]
        moved[weight] = torch.linalg.qr(torch.randn(held.shape))[0]
        held.copy_(moved[weight])
    loss.backward()
    molegrad.prepare()
    (twin(inputs) * target).sum().backward()
    for weight, twin_weight in ((model[0].weight, twin[0].weight), (model[2].weight, twin[2].weight)):
        rank = optimizer.state[weight]["frame"].shape[-1]
        grad = frame.orient(twin_weight.grad, frame.resolve_side(weight.shape, "right", rank))
        torch.testing.assert_close(optimizer._pending[weight].projected, grad @ moved[weight])


def test_molegrad_leaves_full_space_non_linears_on_autograd_and_refuses_tracked_ones():
    """Full-space matrices (narrow Linears or stacked grouped convs `[G, c_out, c_in*k*k]`) have no
    subspace, so Molegrad leaves them on PyTorch autograd without polluting `grad_capture`, while
    still refusing tracked non-Linears."""

    class _Mixed(torch.nn.Module):
        def __init__(self, stack_shape):
            super().__init__()
            self.lin = torch.nn.Linear(IN, HIDDEN, bias=False)
            self.narrow = torch.nn.Linear(HIDDEN, 32, bias=False)
            self.stack = torch.nn.Parameter(torch.randn(*stack_shape) * 0.05)

        def forward(self, x):
            y = self.narrow(self.lin(x))
            return y.sum() + (self.stack * self.stack).sum()

    torch.manual_seed(0)
    full_model = _Mixed((3, 32, 96))  # min(32, 96) = 32 -> full space at rank_fraction = 0.1
    opt = UsuiTrack(
        [{"params": [full_model.lin.weight, full_model.narrow.weight, full_model.stack]}],
        lr=1e-2, rank_fraction=0.1, diagnostics=True,
    )
    Molegrad(full_model, opt)
    assert isinstance(full_model.lin, MoleLinear) and not full_model.lin.weight.requires_grad
    assert type(full_model.narrow) is torch.nn.Linear and full_model.narrow.weight.requires_grad
    assert full_model.stack.requires_grad
    before = [p.detach().clone() for p in (full_model.lin.weight, full_model.narrow.weight, full_model.stack)]
    full_model(torch.randn(2, 4, IN)).backward()
    opt.step()
    for p, old in zip((full_model.lin.weight, full_model.narrow.weight, full_model.stack), before, strict=True):
        assert not torch.equal(p, old)
    drained = opt.pop_diagnostics()
    assert "grad_capture" not in drained and "relative_step" in drained

    tracked_model = _Mixed((2, 160, 320))  # tracked (r = 32 < 160 / 4) -> must still be refused
    opt_tracked = UsuiTrack([tracked_model.lin.weight, tracked_model.stack], lr=1e-2, rank_fraction=0.1)
    with pytest.raises(ValueError, match="not Linears"):
        Molegrad(tracked_model, opt_tracked)


class _StackedBlock(torch.nn.Module):
    def __init__(self, bias: bool = True):
        super().__init__()
        self.qkv = StackedLinear(3, IN, HIDDEN, bias=bias)
        self.proj = StackedLinear(2, HIDDEN, IN, bias=False)

    def forward(self, h):
        def body(x):
            q, k, v = self.qkv(x).unbind(-2)
            mixed = torch.tanh(q + k * 0.5 - v * 0.25)
            out = self.proj(mixed)
            return out[..., 0, :] + out[..., 1, :]
        return checkpoint(body, h, use_reentrant=False)


def test_stacked_linear_matches_g_path_across_steps_sides_bias_and_accumulation():
    """`StackedLinear` under `Molegrad` matches the ordinary `G` path across both
    sides, bias, activation checkpointing, and micro-batch accumulation."""

    def build():
        torch.manual_seed(0)
        model = _StackedBlock(bias=True)
        groups = [
            {"params": [model.qkv.weight], "side": "right"},
            {"params": [model.proj.weight], "side": "left"},
        ]
        opt = UsuiTrack(groups, lr=1e-3, rank_fraction=0.1, diagnostics=True)
        bias_opt = torch.optim.SGD([model.qkv.bias], lr=1e-3)
        return model, opt, bias_opt

    model, opt, bias_opt = build()
    Molegrad(model, opt)
    assert isinstance(model.qkv, MoleStackedLinear) and not model.qkv.weight.requires_grad
    assert isinstance(model.proj, MoleStackedLinear) and not model.proj.weight.requires_grad
    assert model.qkv.bias.requires_grad
    twin, twin_opt, twin_bias_opt = build()

    for step in range(4):
        batches = [_batch(2 * step)] if step == 0 else [_batch(2 * step), _batch(2 * step + 1)]
        for x, target in batches:
            x_m = x.clone().requires_grad_()
            x_t = x.clone().requires_grad_()
            (model(x_m) * target).sum().backward()
            (twin(x_t) * target).sum().backward()
            torch.testing.assert_close(x_m.grad, x_t.grad, rtol=1e-4, atol=1e-4)
        opt.step()
        bias_opt.step()
        bias_opt.zero_grad()
        twin_opt.step()
        twin_bias_opt.step()
        twin_bias_opt.zero_grad()

    for p, tp in ((model.qkv.weight, twin.qkv.weight), (model.proj.weight, twin.proj.weight), (model.qkv.bias, twin.qkv.bias)):
        torch.testing.assert_close(p, tp, rtol=1e-4, atol=1e-4)
    drained = opt.pop_diagnostics()
    assert "relative_step" in drained and "grad_capture" not in drained
    with torch.no_grad():
        x, _ = _batch(99)
        torch.testing.assert_close(model(x), twin(x))


class _GroupedBlock(torch.nn.Module):
    def __init__(self, experts: int = 4):
        super().__init__()
        self.up = GroupedLinear(experts, IN, HIDDEN)
        self.down = GroupedLinear(experts, HIDDEN, IN)

    def forward(self, h, offs):
        return checkpoint(lambda x: self.down(torch.tanh(self.up(x, offs)), offs), h, use_reentrant=False)


def test_grouped_linear_matches_g_path_across_steps_sides_empty_expert_and_accumulation():
    """`GroupedLinear` under `Molegrad` matches the ordinary `G` path across both
    sides, ragged unaligned offsets, an empty expert, checkpointing, and accumulation."""

    def build():
        torch.manual_seed(0)
        model = _GroupedBlock(experts=4)
        groups = [
            {"params": [model.up.weight], "side": "right"},
            {"params": [model.down.weight], "side": "left"},
        ]
        opt = UsuiTrack(groups, lr=1e-3, rank_fraction=0.1, diagnostics=True)
        return model, opt

    def moe_batch(seed):
        g = torch.Generator().manual_seed(seed)
        # Expert 2 gets 0 tokens; others are unaligned (13, 27, 0, 24 -> T=64).
        counts = torch.tensor([13, 27, 0, 24], dtype=torch.int32)
        offs = counts.cumsum(0, dtype=torch.int32)
        return torch.randn(64, IN, generator=g), torch.randn(64, IN, generator=g), offs

    model, opt = build()
    Molegrad(model, opt)
    assert isinstance(model.up, MoleGroupedLinear) and not model.up.weight.requires_grad
    assert isinstance(model.down, MoleGroupedLinear) and not model.down.weight.requires_grad
    twin, twin_opt = build()

    for step in range(4):
        batches = [moe_batch(2 * step)] if step == 0 else [moe_batch(2 * step), moe_batch(2 * step + 1)]
        for x, target, offs in batches:
            x_m = x.clone().requires_grad_()
            x_t = x.clone().requires_grad_()
            (model(x_m, offs) * target).sum().backward()
            (twin(x_t, offs) * target).sum().backward()
            torch.testing.assert_close(x_m.grad, x_t.grad, rtol=1e-4, atol=1e-4)
        opt.step()
        twin_opt.step()

    for p, tp in ((model.up.weight, twin.up.weight), (model.down.weight, twin.down.weight)):
        torch.testing.assert_close(p, tp, rtol=1e-4, atol=1e-4)
    drained = opt.pop_diagnostics()
    assert "relative_step" in drained and "grad_capture" not in drained
    with torch.no_grad():
        x, _, offs = moe_batch(99)
        torch.testing.assert_close(model(x, offs), twin(x, offs))


def test_custom_3d_functional_preserves_state_dict_and_matches_g_path():
    """Pretrained-style raw 3D `nn.Parameter`s bound via `custom=` keep their exact
    `state_dict` keys, support tracked + full-space parameters transparently, re-bind
    on `load_state_dict`, and warn if `zero_grad` drops unconsumed leaves."""

    class _RawModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Parameter(torch.randn(3, HIDDEN, IN) * 0.05)
            self.experts = torch.nn.Parameter(torch.randn(4, IN, HIDDEN) * 0.05)
            # Full-space 3D stack (min(32, 96) = 32 -> full at rank_fraction=0.1)
            self.narrow = torch.nn.Parameter(torch.randn(2, 32, IN) * 0.05)

    def build():
        torch.manual_seed(0)
        model = _RawModel()
        opt = UsuiTrack(
            [
                {"params": [model.qkv, model.narrow], "side": "right"},
                {"params": [model.experts], "side": "left"},
            ],
            lr=1e-3,
            rank_fraction=0.1,
        )
        return model, opt

    model, opt = build()
    keys_before = list(model.state_dict().keys())
    mole = Molegrad(model, opt, custom=[model.qkv, model.experts, model.narrow])
    assert list(model.state_dict().keys()) == keys_before
    assert not model.qkv.requires_grad and not model.experts.requires_grad
    assert model.narrow.requires_grad  # full-space stays on autograd
    twin, twin_opt = build()

    offs = torch.tensor([16, 32, 48, 64], dtype=torch.int32)
    for step in range(3):
        g = torch.Generator().manual_seed(step)
        x = torch.randn(2, 32, IN, generator=g)
        target = torch.randn(64, IN, generator=g)

        # Molegrad functional path
        y_qkv = mole.stacked_linear(x, model.qkv).sum(dim=-2).reshape(64, HIDDEN)
        y_exp = mole.grouped_linear(torch.tanh(y_qkv), model.experts, offs)
        y_nar = mole.stacked_linear(x, model.narrow).sum()
        ((y_exp * target).sum() + y_nar).backward()
        opt.step()

        # Plain autograd G path
        ty_qkv = torch.nn.functional.linear(x, twin.qkv.reshape(-1, IN)).unflatten(-1, (3, HIDDEN)).sum(dim=-2).reshape(64, HIDDEN)
        ty_exp = torch.nn.functional.grouped_mm(torch.tanh(ty_qkv), twin.experts.mT, offs=offs)
        ty_nar = torch.nn.functional.linear(x, twin.narrow.reshape(-1, IN)).unflatten(-1, (2, 32)).sum()
        ((ty_exp * target).sum() + ty_nar).backward()
        twin_opt.step()

    for p, tp in ((model.qkv, twin.qkv), (model.experts, twin.experts), (model.narrow, twin.narrow)):
        torch.testing.assert_close(p, tp, rtol=1e-4, atol=1e-4)

    # load_state_dict re-binds live frame/moment buffers
    saved = copy.deepcopy(opt.state_dict())
    opt.load_state_dict(saved)
    assert mole._bindings[model.qkv].basis is opt.state[model.qkv]["frame"]
    assert mole._bindings[model.experts].moment is opt.state[model.experts]["moment"]

    # zero_grad warns on unconsumed custom 3D leaves
    mole.stacked_linear(torch.randn(2, 4, IN), model.qkv).sum().backward()
    with pytest.warns(UserWarning, match="dropped"):
        opt.zero_grad()


def test_full_space_stacked_and_grouped_linears_stay_on_autograd():
    torch.manual_seed(0)
    model = torch.nn.ModuleDict({
        "stacked": StackedLinear(3, IN, 32, bias=False),
        "grouped": GroupedLinear(4, 32, IN),
    })
    opt = UsuiTrack(model.parameters(), lr=1e-3, rank_fraction=0.1)
    Molegrad(model, opt)
    assert type(model["stacked"]) is StackedLinear and model["stacked"].weight.requires_grad
    assert type(model["grouped"]) is GroupedLinear and model["grouped"].weight.requires_grad
    offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    h = model["stacked"](torch.randn(16, IN)).sum(dim=-2)
    target = torch.randn(16, IN)
    (model["grouped"](h, offs) * target).sum().backward()
    opt.step()
    assert set(opt.state[model["stacked"].weight]) == {"moment"}
    assert set(opt.state[model["grouped"].weight]) == {"moment"}


def test_3d_molegrad_refuses_bad_wiring():
    class _SubStacked(StackedLinear):
        def forward(self, x):
            return super().forward(x) * 2

    class _SubGrouped(GroupedLinear):
        def forward(self, x, offs):
            return super().forward(x, offs) * 2

    # 1. StackedLinear.bias passed to UsuiTrack
    s = StackedLinear(3, IN, HIDDEN, bias=True)
    opt = UsuiTrack([s.weight, s.bias], lr=1e-3, rank_fraction=0.1)
    with pytest.raises(ValueError, match="bias is not a linear map"):
        Molegrad(s, opt)

    # 2. Subclasses refused
    for mod in (_SubStacked(3, IN, HIDDEN, bias=False), _SubGrouped(4, IN, HIDDEN)):
        opt = UsuiTrack([mod.weight], lr=1e-3, rank_fraction=0.1)
        with pytest.raises(ValueError, match="has its own forward"):
            Molegrad(mod, opt)

    # 3. Passing auto-wrapped module's weight in custom=
    s_nobias = StackedLinear(3, IN, HIDDEN, bias=False)
    opt = UsuiTrack([s_nobias.weight], lr=1e-3, rank_fraction=0.1)
    with pytest.raises(ValueError, match="wrapped automatically"):
        Molegrad(s_nobias, opt, custom=[s_nobias.weight])

    # 4. Non-3D custom parameter
    lin = torch.nn.Linear(IN, HIDDEN, bias=False)
    opt = UsuiTrack([lin.weight], lr=1e-3, rank_fraction=0.1)
    with pytest.raises(ValueError, match="3D stack"):
        Molegrad(lin, opt, custom=[lin.weight])

    # 5. Custom parameter not in optimizer
    orphan = torch.nn.Parameter(torch.randn(2, HIDDEN, IN))
    with pytest.raises(ValueError, match="not managed by the optimizer"):
        Molegrad(lin, opt, custom=[orphan])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_3d_molegrad_compiles_fullgraph_on_cuda():
    """Both module (`StackedLinear`, `GroupedLinear`) and functional (`custom=`)
    3D Molegrad paths compile with `fullgraph=True` on CUDA bf16 and match `G`."""

    class _CudaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = StackedLinear(3, 128, 128, bias=False)
            self.moe = GroupedLinear(4, 128, 128)
            self.raw_qkv = torch.nn.Parameter(torch.randn(3, 128, 128) * 0.05)
            self.raw_moe = torch.nn.Parameter(torch.randn(4, 128, 128) * 0.05)

    def build():
        torch.manual_seed(0)
        net = _CudaNet().to("cuda", torch.bfloat16)
        opt = UsuiTrack(net.parameters(), lr=1e-3, rank_fraction=0.1)
        return net, opt

    net, opt = build()
    mole = Molegrad(net, opt, custom=[net.raw_qkv, net.raw_moe])
    twin, twin_opt = build()

    def run_mole(x, xm, offs, t_qkv, t_moe):
        y1 = (net.qkv(x) * t_qkv).sum() + (net.moe(xm, offs) * t_moe).sum()
        y2 = (mole.stacked_linear(x, net.raw_qkv) * t_qkv).sum() + (mole.grouped_linear(xm, net.raw_moe, offs) * t_moe).sum()
        return y1 + y2

    compiled = torch.compile(run_mole, fullgraph=True)
    x = torch.randn(4, 16, 128, device="cuda", dtype=torch.bfloat16)
    xm = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    t_qkv = torch.randn(4, 16, 3, 128, device="cuda", dtype=torch.bfloat16)
    t_moe = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    offs = torch.tensor([16, 32, 48, 64], dtype=torch.int32, device="cuda")

    for _ in range(2):
        compiled(x, xm, offs, t_qkv, t_moe).backward()
        opt.step()

        ty1 = (twin.qkv(x) * t_qkv).sum() + (twin.moe(xm, offs) * t_moe).sum()
        ty2 = (
            (torch.nn.functional.linear(x, twin.raw_qkv.reshape(-1, 128)).unflatten(-1, (3, 128)) * t_qkv).sum()
            + (torch.nn.functional.grouped_mm(xm, twin.raw_moe.mT, offs=offs) * t_moe).sum()
        )
        (ty1 + ty2).backward()
        twin_opt.step()

    for p, tp in zip(net.parameters(), twin.parameters(), strict=True):
        # bf16 stochastic rounding draws differ only if RNG shifts; compare close in bf16 scale.
        torch.testing.assert_close(p, tp, atol=2e-2, rtol=2e-2)


def test_3d_molegrad_sanitizes_and_counts_nonfinite_per_slice():
    torch.manual_seed(0)
    layer = StackedLinear(3, IN, HIDDEN, bias=False)
    opt = UsuiTrack([layer.weight], lr=1e-3, rank_fraction=0.1, diagnostics=True)
    Molegrad(layer, opt)
    x = torch.randn(2, 8, IN)
    y = layer(x)
    grad = torch.randn_like(y)
    grad[..., 1, :] = float("nan")
    y.backward(grad)
    before = layer.weight.detach().clone()
    opt.step()
    assert torch.isfinite(layer.weight).all()
    assert not torch.equal(layer.weight[0], before[0])
    assert torch.equal(layer.weight[1], before[1])  # zeroed slice held still on step 1
    assert not torch.equal(layer.weight[2], before[2])
    assert opt.pop_diagnostics()["nonfinite_grads"] == 1.0


def test_molegrad_skips_frozen_weights_and_rebinds_side_on_load():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(IN, HIDDEN, bias=False),
        torch.nn.Linear(HIDDEN, IN, bias=False),
    )
    model[0].weight.requires_grad_(False)
    frozen_before = model[0].weight.detach().clone()
    opt = UsuiTrack(model.parameters(), lr=1e-2, rank_fraction=0.1, side="right")
    mole = Molegrad(model, opt)
    assert type(model[0]) is torch.nn.Linear
    assert model[0].weight not in mole._bindings
    model(torch.randn(4, IN)).sum().backward()
    opt.step()
    assert torch.equal(model[0].weight.detach(), frozen_before)

    # Loading a checkpoint with a different side rebinds right/z/action shapes cleanly.
    other = torch.nn.Linear(HIDDEN, IN, bias=False)
    other_opt = UsuiTrack([other.weight], lr=1e-2, rank_fraction=0.1, side="left")
    other(torch.randn(4, HIDDEN)).sum().backward()
    other_opt.step()
    live = torch.nn.Linear(HIDDEN, IN, bias=False)
    live_opt = UsuiTrack([live.weight], lr=1e-2, rank_fraction=0.1, side="right")
    live_mole = Molegrad(live, live_opt)
    live_opt.load_state_dict(copy.deepcopy(other_opt.state_dict()))
    assert live_mole._bindings[live.weight].right is False
    live(torch.randn(4, HIDDEN)).sum().backward()
    live_opt.step()
