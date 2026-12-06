"""Weight gradients without `G` (SPEC, "Molegrad")."""

import copy
import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from usuitrack import Molegrad, UsuiTrack, frame
from usuitrack.molegrad import MoleLinear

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
        estimate_ratio = (prepared.raw_norm / grad.norm()).item()
        assert 0.5 < estimate_ratio < 1.5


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
    # fp32 first: the bf16 matrix must not inherit its probes.
    model = torch.nn.ModuleDict({"fp32": torch.nn.Linear(IN, HIDDEN, bias=False), "bf16": torch.nn.Linear(IN, HIDDEN, bias=False).bfloat16()})
    optimizer = UsuiTrack(model.parameters(), rank_fraction=0.1, diagnostics=True)
    Molegrad(model, optimizer)
    inputs = _batch(0)[0]
    (model["bf16"](inputs.bfloat16()).float().sum() + model["fp32"](inputs).sum()).backward()
    optimizer.step()


@pytest.mark.parametrize("compiled", [False, True])
def test_molegrad_skips_probes_when_diagnostics_are_off(compiled):
    """With diagnostics off, Molegrad skips the 16-probe sketch and cat, still matches
    the G path across steps, and still flags non-finite streams via `raw_norm`."""
    block, optimizer = _setup(diagnostics=False)
    mole = Molegrad(block, optimizer)
    assert block.w1.probes is None and block.w1.probed is None
    assert block.w2.probes is None and block.w2.probed is None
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
    # A non-finite stream still produces a non-finite `raw_norm` before sanitizing.
    inputs, target = _batch(9)
    target = target.clone()
    target[0, 0, 0] = torch.nan
    (run(inputs) * target).sum().backward()
    mole.prepare()
    assert all(not torch.isfinite(optimizer._pending[m.weight].raw_norm) for m in (block.w1, block.w2))
    optimizer.step()
    assert all(torch.isfinite(m.weight).all() for m in (block.w1, block.w2))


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


def test_capture_over_the_probe_estimate_is_published_as_a_probe_read():
    torch.manual_seed(0)
    block = _Block()
    groups = [{"params": [block.w1.weight], "side": "right"}, {"params": [block.w2.weight], "side": "left"}]
    optimizer = UsuiTrack(groups, lr=1e-3, rank_fraction=0.1, diagnostics=True)
    Molegrad(block, optimizer)
    for step in range(3):
        _loss(block, _batch(step)).backward()
        optimizer.step()
    drained = optimizer.pop_diagnostics()
    assert "grad_capture" not in drained
    assert 0.0 < drained["grad_capture_probe"] < 2.0


def _zero_target_batch(seed):
    """A batch whose loss gradient is zero: every weight gradient is exactly zero."""

    inputs, target = _batch(seed)
    return inputs, torch.zeros_like(target)


def test_a_zero_first_gradient_fits_an_orthonormal_frame_and_moves_no_weight():
    """SPEC step 2: the fit takes the first gradient as it is; a zero one fits an
    arbitrary orthonormal frame, and its zero moment writes nothing."""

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
    groups = [{"params": [first]}, {"params": [last], "step_rule": "fixed"}]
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
    assert "grad_capture" not in drained and "grad_capture_probe" in drained

    tracked_model = _Mixed((2, 160, 320))  # tracked (r = 32 < 160 / 4) -> must still be refused
    opt_tracked = UsuiTrack([tracked_model.lin.weight, tracked_model.stack], lr=1e-2, rank_fraction=0.1)
    with pytest.raises(ValueError, match="not Linears"):
        Molegrad(tracked_model, opt_tracked)
