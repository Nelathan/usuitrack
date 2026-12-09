import copy
import math

import pytest
import torch
from torch import Tensor

from usuitrack import UsuiTrack
from usuitrack import frame
from usuitrack.diagnostics import READS
from usuitrack.polar import unit_polar


# A representative transformer-ish weight. Small toy shapes like (8, 4) put the
# rank straight into its floor, so every test would silently exercise a rank-1
# frame. RANK_FRACTION is chosen so this shape runs at exactly RANK, below the cap.
ROWS, COLS, RANK = 256, 160, 32
RANK_FRACTION = RANK / math.sqrt(ROWS * COLS)


def _two_matrix_optimizer(**kwargs):
    params = [
        torch.nn.Parameter(torch.randn(ROWS, COLS)),
        torch.nn.Parameter(torch.randn(ROWS, COLS)),
    ]
    return params, UsuiTrack(params, lr=1e-3, rank_fraction=RANK_FRACTION, **kwargs)


def _run(params, optimizer, steps):
    for _ in range(steps):
        for param in params:
            param.grad = torch.randn_like(param)
        optimizer.step()


def _backward(param: Tensor, gradient: Tensor) -> None:
    """Deliver `gradient` through autograd, so post-accumulate hooks fire."""
    (param * gradient).sum().backward()


def test_rejects_non_matrix():
    with pytest.raises(ValueError, match="2D matrix"):
        UsuiTrack([torch.nn.Parameter(torch.randn(4))])


def test_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="side"):
        UsuiTrack([torch.nn.Parameter(torch.randn(ROWS, COLS))], side="residual")


def test_frame_moves_every_step_after_the_one_that_fits_it():
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION)

    _run([weight], optimizer, 1)
    fitted = optimizer.state[weight]["frame"].clone()
    _run([weight], optimizer, 1)
    moved = optimizer.state[weight]["frame"]
    residual = moved - fitted @ (fitted.mT @ moved)
    assert float(residual.norm() / math.sqrt(RANK)) > 1e-3


def test_only_the_frame_and_the_moment_are_kept():
    """UsuiTrack keeps a frame, a projected first moment, and a scalar EMA weight per tracked matrix."""
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer()
    _run(params, optimizer, 4)

    for param in params:
        state = optimizer.state[param]
        assert set(state) == {"frame", "moment", "ema_weight"}
        assert tuple(state["frame"].shape) == (COLS, RANK)
        assert tuple(state["moment"].shape) == (ROWS, RANK)
        assert state["ema_weight"].shape == ()
        assert state["ema_weight"].dtype is torch.float32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton write runs on CUDA"))])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("shape", [(64, 512), (512, 64)])
def test_a_narrow_matrix_steps_in_its_full_space(shape, side, device):
    """A rank of half the shorter side takes all of it, on that side whatever `side` says:
    no frame, the moment is the whole oriented gradient's, and the step is its unit polar factor at `lr` of `||W||` (on CUDA up to the write's TF32 lift). A
    checkpoint carries it on."""
    torch.manual_seed(0)
    rank = frame.rank(torch.Size(shape), RANK_FRACTION)
    assert rank == min(shape)
    weight = torch.nn.Parameter(torch.randn(*shape, device=device))
    optimizer = UsuiTrack([weight], lr=0.01, beta=0.9, rank_fraction=RANK_FRACTION, side=side)
    tall = shape[0] >= shape[1]
    start = weight.detach().clone()
    expected, moment = start.clone(), torch.zeros(max(shape), rank, device=device)
    gradients = [torch.randn(*shape, device=device) for _ in range(5)]
    for gradient in gradients[:3]:
        weight.grad = gradient.clone()
        optimizer.step()
        oriented = gradient if tall else gradient.mT
        moment = 0.9 * moment + 0.1 * oriented / oriented.norm()
        direction = unit_polar(moment)
        expected = expected - 0.01 * expected.norm() * (direction if tall else direction.mT)
    assert torch.linalg.vector_norm(weight.detach() - expected) < (1e-3 if device == "cuda" else 1e-5) * torch.linalg.vector_norm(expected - start)
    state = optimizer.state[weight]
    assert set(state) == {"moment"}

    resumed = torch.nn.Parameter(weight.detach().clone())
    loaded = UsuiTrack([resumed], lr=0.01, beta=0.9, rank_fraction=RANK_FRACTION, side=side)
    loaded.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for gradient in gradients[3:]:
        weight.grad, resumed.grad = gradient.clone(), gradient.clone()
        optimizer.step()
        loaded.step()
    torch.testing.assert_close(resumed, weight)


def test_a_checkpoint_tracking_a_matrix_that_is_now_full_is_refused(monkeypatch):
    """A checkpoint from before the full space tracks a frame for a matrix that now steps in it,
    and its moment is in that frame's coordinates: the load says so instead of failing on a shape."""
    weight = torch.nn.Parameter(torch.randn(512, 64))
    monkeypatch.setattr(frame, "FULL_SHARE", 0)
    tracked = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION)
    weight.grad = torch.randn_like(weight)
    tracked.step()
    checkpoint = tracked.state_dict()
    monkeypatch.undo()
    full = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION)
    with pytest.raises(ValueError, match="now steps in its full space"):
        full.load_state_dict(checkpoint)


@pytest.mark.parametrize("options", [dict(step_rule="fixed"), dict(norm_bounds=(1.0, 1.0))])
def test_a_narrow_matrix_holds_no_frame_under_any_group_setting(options):
    """No setting gives a matrix in its full space a frame: it draws none, and under release its
    step is the ordinary step's, bit for bit."""
    torch.manual_seed(0)
    start = torch.randn(512, 64)
    weights = [torch.nn.Parameter(start.clone()) for _ in range(2)]
    gradients = [torch.randn(512, 64) for _ in range(3)]
    optimizers = [UsuiTrack([{"params": [weight], **options}], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=release)
                  for weight, release in zip(weights, (False, True))]
    for gradient in gradients:
        for weight, optimizer in zip(weights, optimizers):
            if optimizer.release_matrix_grads:
                (weight * gradient).sum().backward()
            else:
                weight.grad = gradient.clone()
            optimizer.step()
            assert "frame" not in optimizer.state[weight]
    assert torch.equal(weights[0], weights[1])
    if "norm_bounds" in options:
        torch.testing.assert_close(torch.linalg.vector_norm(weights[0]), torch.tensor(1.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="moves the model to CUDA")
def test_a_narrow_matrix_takes_the_device_and_dtype_it_trains_in():
    """The full space's state is bound at the first step, as a fit is, so an optimizer built
    before the model moves and casts steps it where it lands."""
    linear = torch.nn.Linear(512, 64, bias=False)
    optimizer = UsuiTrack(linear.parameters(), lr=0.01, rank_fraction=RANK_FRACTION)
    linear.cuda().bfloat16()
    linear.weight.grad = torch.randn_like(linear.weight)
    optimizer.step()
    held = optimizer.state[linear.weight]
    assert held["moment"].device.type == "cuda" and held["moment"].dtype is torch.bfloat16


def test_release_matches_ordinary_step_exactly():
    torch.manual_seed(0)
    ordinary_weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    released_weight = torch.nn.Parameter(ordinary_weight.detach().clone())
    ordinary = UsuiTrack([ordinary_weight], lr=0.01, rank_fraction=RANK_FRACTION)
    released = UsuiTrack([released_weight], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=True)

    for _ in range(3):
        gradient = torch.randn(ROWS, COLS)
        _backward(ordinary_weight, gradient)
        _backward(released_weight, gradient)
        assert released_weight.grad is None
        ordinary.step()
        released.step()
        torch.testing.assert_close(ordinary_weight, released_weight, rtol=0, atol=0)


def test_release_hooks_cover_a_group_added_later():
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    late = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([weight], rank_fraction=RANK_FRACTION, release_matrix_grads=True)
    optimizer.add_param_group({"params": [late]})

    _backward(late, torch.randn(ROWS, COLS))
    assert late.grad is None


def test_plain_gradient_accumulation_matches_a_presummed_gradient():
    """Two backward() calls before one step() leave a summed gradient, and
    step() reads it as one gradient: the estimator a batch of both gives."""

    torch.manual_seed(2)
    accumulated = torch.nn.Parameter(torch.randn(ROWS, COLS))
    presummed = torch.nn.Parameter(accumulated.detach().clone())
    first, second = torch.randn(ROWS, COLS), torch.randn(ROWS, COLS)

    _backward(accumulated, first)
    _backward(accumulated, second)
    presummed.grad = first + second

    UsuiTrack([accumulated], lr=0.01, rank_fraction=RANK_FRACTION).step()
    UsuiTrack([presummed], lr=0.01, rank_fraction=RANK_FRACTION).step()
    torch.testing.assert_close(accumulated, presummed, rtol=0, atol=0)


def test_accumulation_under_release_matches_ordinary_accumulation():
    """Both `Z = G_o Q` and `A = G_o^T M` are linear in `G`, so micro-batch backwards
    under `release_matrix_grads=True` accumulate into pending buffers identically to
    summing `G` across multiple steps (both tracked and full-space), omitting
    `grad_capture` when more than one micro-batch contributed."""

    torch.manual_seed(3)
    for shape in ((ROWS, COLS), (512, 64)):  # tracked and full-space
        base = torch.randn(*shape)
        released = torch.nn.Parameter(base.clone())
        ordinary = torch.nn.Parameter(base.clone())
        opt_rel = UsuiTrack([released], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=True, diagnostics=True)
        opt_ord = UsuiTrack([ordinary], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=False)
        for _step in range(3):
            g1, g2 = torch.randn(*shape), torch.randn(*shape)
            _backward(released, g1)
            assert released.grad is None
            _backward(released, g2)
            assert released.grad is None
            ordinary.grad = g1 + g2
            opt_rel.step()
            opt_ord.step()
        torch.testing.assert_close(released.detach(), ordinary.detach(), rtol=1e-4, atol=1e-4)
        drained = opt_rel.pop_diagnostics()
        assert "grad_capture" not in drained
        assert drained["nonfinite_grads"] == 0.0

    # A non-finite micro-batch still flags `nonfinite_grads` and `raw_norm` while keeping weights finite.
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    opt = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=True, diagnostics=True)
    _backward(weight, torch.randn(ROWS, COLS))
    bad = torch.randn(ROWS, COLS)
    bad[0, 0] = float("nan")
    _backward(weight, bad)
    assert not torch.isfinite(opt._pending[weight].raw_norm)
    opt.step()
    assert torch.isfinite(weight).all()
    assert opt.pop_diagnostics()["nonfinite_grads"] == 1.0


def test_zero_grad_drops_pending_prepared_work():
    """An escape hatch for a loop that bails out between backward and step."""

    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([weight], rank_fraction=RANK_FRACTION, release_matrix_grads=True)
    _backward(weight, torch.randn(ROWS, COLS))
    with pytest.warns(UserWarning, match="dropped 1 prepared"):
        optimizer.zero_grad()
    before = weight.detach().clone()
    optimizer.step()
    assert torch.equal(weight, before)


def test_state_dict_resume_matches_uninterrupted_run():
    torch.manual_seed(1)
    first = torch.nn.Parameter(torch.randn(ROWS, COLS))
    first_optimizer = UsuiTrack([first], lr=0.01, rank_fraction=RANK_FRACTION)
    _run([first], first_optimizer, 2)

    second = torch.nn.Parameter(first.detach().clone())
    second_optimizer = UsuiTrack([second], lr=0.01, rank_fraction=RANK_FRACTION)
    second_optimizer.load_state_dict(copy.deepcopy(first_optimizer.state_dict()))

    # Two steps: the first's write reads only the held frame, so only the second sees the frame's moment.
    for _ in range(2):
        gradient = torch.randn_like(first)
        first.grad = gradient.clone()
        second.grad = gradient.clone()
        first_optimizer.step()
        second_optimizer.step()
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_the_frame_follows_the_persistence_aim():
    """Each step after the fit aims along `G^T M_{t-1}` and turns by the
    coherence-scaled geodesic angle `follow_eta(M_t, ema_weight, beta)`."""
    from usuitrack.optimizer import TRACKER_ETA, TRACKER_ETA_MAX

    torch.manual_seed(1)
    beta = 0.95
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([weight], lr=0.01, beta=beta, rank_fraction=RANK_FRACTION)
    _run([weight], optimizer, 1)
    for _ in range(3):
        held = optimizer.state[weight]["frame"].clone()
        prev_moment = optimizer.state[weight]["moment"].clone()
        prev_w = optimizer.state[weight]["ema_weight"].clone()
        weight.grad = torch.randn_like(weight)
        projected, aim = frame.project_and_aim(weight.grad.clone(), held, prev_moment)
        blended = beta * prev_moment + (1.0 - beta) * (projected / projected.norm().clamp_min(1e-12))
        ema_w = beta * prev_w + (1.0 - beta)
        eta = frame.follow_eta(blended, ema_w, beta, TRACKER_ETA, TRACKER_ETA_MAX)
        optimizer.step()
        torch.testing.assert_close(optimizer.state[weight]["frame"], frame.follow(held, aim, eta).frame)


def test_coherence_scaled_eta_snaps_on_signal_and_cruises_on_white_noise():
    """Coherent gradients snap at `TRACKER_ETA_MAX`; warmed-up white noise
    cruises near `TRACKER_ETA` across different `beta` values."""
    from usuitrack.optimizer import TRACKER_ETA, TRACKER_ETA_MAX

    # Coherent constant gradient -> hits TRACKER_ETA_MAX on step 2+.
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(ROWS, COLS))
    opt = UsuiTrack([w], lr=1e-4, beta=0.95, rank_fraction=RANK_FRACTION, diagnostics=True)
    fixed_grad = torch.randn(ROWS, COLS)
    w.grad = fixed_grad.clone()
    opt.step()
    opt.pop_diagnostics()
    w.grad = fixed_grad.clone()
    opt.step()
    d = opt.pop_diagnostics()
    assert d["transport_speed"] == pytest.approx(math.sin(TRACKER_ETA_MAX), rel=5e-2)

    # Warmed-up i.i.d. white noise -> cruises near TRACKER_ETA for both beta=0.90 and beta=0.95.
    for beta in (0.90, 0.95):
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(ROWS, COLS))
        opt = UsuiTrack([w], lr=1e-4, beta=beta, rank_fraction=RANK_FRACTION, diagnostics=True)
        for _ in range(150):
            w.grad = torch.randn(ROWS, COLS)
            opt.step()
        opt.pop_diagnostics()
        for _ in range(30):
            w.grad = torch.randn(ROWS, COLS)
            opt.step()
        d = opt.pop_diagnostics()
        assert d["transport_speed"] == pytest.approx(math.sin(TRACKER_ETA), rel=0.15)


def test_legacy_checkpoint_without_ema_weight_loads_cleanly():
    """A v0.2.0 checkpoint carrying only `frame` and `moment` loads with
    `ema_weight = 1` on non-zero moments and continues stepping cleanly."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(ROWS, COLS))
    opt = UsuiTrack([w], lr=1e-3, rank_fraction=RANK_FRACTION)
    _run([w], opt, 3)
    legacy = copy.deepcopy(opt.state_dict())
    for s in legacy["state"].values():
        s.pop("ema_weight", None)

    w2 = torch.nn.Parameter(w.detach().clone())
    opt2 = UsuiTrack([w2], lr=1e-3, rank_fraction=RANK_FRACTION)
    opt2.load_state_dict(legacy)
    assert float(opt2.state[w2]["ema_weight"]) == pytest.approx(1.0)
    w2.grad = torch.randn_like(w2)
    opt2.step()
    assert torch.isfinite(w2).all()


def test_a_loaded_group_is_the_one_the_step_reads():
    """torch rebuilds the group dicts on load; `_group_of` must re-point at the
    live group dict so hyperparameter changes reach release hooks and steps."""

    torch.manual_seed(1)
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    before = weight.detach().clone()
    optimizer = UsuiTrack([weight], lr=1e-4, rank_fraction=RANK_FRACTION, release_matrix_grads=True)
    optimizer.load_state_dict(optimizer.state_dict())
    assert optimizer._group_of[weight] is optimizer.param_groups[0]
    optimizer.param_groups[0]["lr"] = 0.1

    _backward(weight, torch.randn(ROWS, COLS))
    optimizer.step()
    assert (weight.detach() - before).norm().item() / before.norm().item() == pytest.approx(0.1, rel=1e-2)


def test_the_moment_averages_unit_gradients_and_the_step_is_its_polar_factor():
    """The average runs on gradients, and the polar map runs once, on the average.

    One step from a zero moment leaves `(1 - beta)` of the projected gradient at
    unit norm in state -- not of its polar factor -- and the weight moves by the
    polar factor of that moment at unit norm, lifted through the frame that
    measured it, at `lr` of the weight's norm.
    """
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    before = weight.detach().clone()
    optimizer = UsuiTrack([weight], lr=0.1, rank_fraction=RANK_FRACTION, beta=0.9)

    gradient = torch.randn(ROWS, COLS)
    weight.grad = gradient.clone()
    optimizer.step()

    state = optimizer.state[weight]
    q = state["frame"]
    projected = gradient @ q
    torch.testing.assert_close(state["moment"], 0.1 * projected / projected.norm(), atol=1e-6, rtol=0)
    direction = unit_polar(projected)
    torch.testing.assert_close((before - weight.detach()) / (0.1 * before.norm()), direction @ q.mT, atol=1e-4, rtol=0)


def test_a_contested_direction_steps_as_far_as_an_agreed_one():
    """The moment decides where the step points, never how far it goes.

    Both arms feed gradients of identical size; only the sign pattern differs,
    so one moment grows to full length and the other cancels. `G` and `-G`
    share `G^T G`, so the frame contributes nothing to the difference.
    """

    lr = 0.01

    def final_relative_step(signs: list[int]) -> float:
        torch.manual_seed(0)
        weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
        optimizer = UsuiTrack([weight], lr=lr, rank_fraction=RANK_FRACTION, beta=0.9)
        gradient = torch.randn(ROWS, COLS)
        for sign in signs:
            before = weight.detach().clone()
            weight.grad = gradient * sign
            optimizer.step()
            motion = float((weight.detach() - before).norm() / before.norm())
        return motion

    assert final_relative_step([1] * 8) == pytest.approx(lr, rel=0.1)
    assert final_relative_step([1, -1] * 4) == pytest.approx(lr, rel=0.1)


def test_the_update_is_invariant_to_gradient_scale():
    """Why there is no gradient clip: nothing downstream sees the magnitude.

    Each projected gradient enters the moment at unit norm, and the frame's aim
    divides two quadratics in `G`. A 180x blip is included.
    """

    def trajectory(scales: list[float]) -> tuple[Tensor, Tensor]:
        torch.manual_seed(0)
        weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
        optimizer = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION, beta=0.9)
        generator = torch.Generator().manual_seed(7)
        for scale in scales:
            weight.grad = torch.randn(ROWS, COLS, generator=generator) * scale
            optimizer.step()
        return weight.detach().clone(), optimizer.state[weight]["moment"].clone()

    scaled, scaled_moment = trajectory([180.0 if step == 5 else 1.0 for step in range(12)])
    unit, unit_moment = trajectory([1.0] * 12)
    torch.testing.assert_close(scaled, unit, atol=1e-5, rtol=0)
    torch.testing.assert_close(scaled_moment, unit_moment, atol=1e-4, rtol=0)


def test_lr_is_the_relative_step_in_every_module():
    """SPEC step 5: `||dW|| / ||W||` is `lr` whatever the shape, side or scale.
    The polar map's singular values are not exactly one, hence a tolerance on
    shapes; the weight's scale enters exactly."""

    lr = 1e-2

    def relative_step(shape: tuple[int, int], weight_scale: float) -> float:
        torch.manual_seed(0)
        weight = torch.nn.Parameter(weight_scale * torch.randn(*shape))
        before = weight.detach().clone()
        optimizer = UsuiTrack([weight], lr=lr, rank_fraction=RANK_FRACTION)
        weight.grad = torch.randn(*shape)
        optimizer.step()
        return ((before - weight.detach()).norm() / before.norm()).item()

    reference = relative_step((ROWS, COLS), 1.0)
    assert relative_step((ROWS, COLS), 30.0) == pytest.approx(reference, rel=1e-5)
    for shape in ((ROWS, COLS), (COLS, ROWS), (512, 32), (32, 512)):
        assert relative_step(shape, 1.0) == pytest.approx(lr, rel=0.1)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_forced_side_is_the_transposed_problem(side):
    """SPEC identity: transposing the problem and swapping sides transposes the update."""

    torch.manual_seed(0)
    base = torch.randn(ROWS, COLS)
    gradients = [torch.randn(ROWS, COLS) for _ in range(4)]
    swapped = {"left": "right", "right": "left"}[side]

    weight = torch.nn.Parameter(base.clone())
    transposed = torch.nn.Parameter(base.mT.clone())
    optimizer = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION, side=side)
    mirror = UsuiTrack([transposed], lr=0.01, rank_fraction=RANK_FRACTION, side=swapped)
    for gradient in gradients:
        weight.grad = gradient.clone()
        transposed.grad = gradient.mT.clone()
        optimizer.step()
        mirror.step()
    torch.testing.assert_close(weight, transposed.mT, rtol=1e-5, atol=1e-6)


def test_matrices_stepped_together_match_each_stepped_alone():
    """One optimizer over several shapes and ranks steps each matrix as its own
    optimizer would: nothing in a step couples matrices."""

    torch.manual_seed(5)
    shapes = [(160, 256), (160, 264), (384, 384), (64, 512)]
    ranks = [frame.rank(torch.Size(shape), RANK_FRACTION) for shape in shapes]
    assert ranks[0] == ranks[1] != ranks[2]
    assert frame.is_full(torch.Size(shapes[3]), ranks[3])
    base = {shape: torch.randn(*shape) for shape in shapes}
    gradients = {shape: [torch.randn(*shape) for _ in range(6)] for shape in shapes}

    together = {shape: torch.nn.Parameter(base[shape].clone()) for shape in shapes}
    optimizer = UsuiTrack(list(together.values()), lr=0.01, rank_fraction=RANK_FRACTION, side="right")
    separate = {shape: torch.nn.Parameter(base[shape].clone()) for shape in shapes}
    solo = {shape: UsuiTrack([separate[shape]], lr=0.01, rank_fraction=RANK_FRACTION, side="right") for shape in shapes}
    # Match starting random frames across independent optimizer RNG streams.
    for shape in shapes:
        if "frame" in optimizer.state[together[shape]]:
            solo[shape].state[separate[shape]]["frame"].copy_(optimizer.state[together[shape]]["frame"])
    for step in range(6):
        for shape, weight in together.items():
            weight.grad = gradients[shape][step].clone()
        optimizer.step()
    for step in range(6):
        for shape in shapes:
            separate[shape].grad = gradients[shape][step].clone()
            solo[shape].step()

    for shape in shapes:
        torch.testing.assert_close(together[shape], separate[shape], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("block_bytes", [None, 1])
def test_a_block_steps_its_matrices_as_each_would_step_alone(monkeypatch, block_bytes):
    """Same-shaped matrices step batched, as one block or, under a cap of one byte, one each;
    a step that reaches only some members leaves the others' weights and state as they were."""

    import usuitrack.optimizer

    if block_bytes is not None:
        monkeypatch.setattr(usuitrack.optimizer, "BLOCK_BYTES", block_bytes)
    torch.manual_seed(6)
    # (64, 512) is in its full space.
    shapes = [(160, 256), (64, 512), (160, 256), (160, 256)]
    base = [torch.randn(*shape) for shape in shapes]
    # The middle (160, 256) gets no gradient on step 3, so its block steps a subset there.
    gradients = [[None if (step, k) == (3, 2) else torch.randn(*shape) for k, shape in enumerate(shapes)] for step in range(6)]

    together = [torch.nn.Parameter(weight.clone()) for weight in base]
    optimizer = UsuiTrack(together, lr=0.01, rank_fraction=RANK_FRACTION, side="right")
    separate = [torch.nn.Parameter(weight.clone()) for weight in base]
    solo = [UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION, side="right") for weight in separate]
    for k in range(len(shapes)):
        if "frame" in optimizer.state[together[k]]:
            solo[k].state[separate[k]]["frame"].copy_(optimizer.state[together[k]]["frame"])
    for step in range(6):
        for k in range(len(shapes)):
            gradient = gradients[step][k]
            together[k].grad = None if gradient is None else gradient.clone()
            if gradient is not None:
                separate[k].grad = gradient.clone()
                solo[k].step()
        optimizer.step()

    for k in range(len(shapes)):
        torch.testing.assert_close(together[k], separate[k], rtol=1e-5, atol=1e-6)
        state = optimizer.state[together[k]]
        assert set(state) == set(solo[k].state[separate[k]])
        for name, value in state.items():
            torch.testing.assert_close(value, solo[k].state[separate[k]][name], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton blend runs on CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("need_cosine", [False, True])
def test_cuda_blend_moment_matches_eager(dtype, need_cosine):
    """Fused CUDA `blend_moment` matches eager fp32 blend and `grad_moment_cosine`, including zero slices."""
    from usuitrack.write import blend_moment

    torch.manual_seed(0)
    held = torch.randn(4, 130, 64, device="cuda", dtype=dtype)
    projected = torch.randn(4, 130, 64, device="cuda", dtype=dtype)
    held[1].zero_()
    projected[2].zero_()
    beta = 0.95

    out, pnorm, cos = blend_moment(held, projected, beta, need_cosine=need_cosine)

    pf = projected.float()
    ref_pnorm = torch.linalg.vector_norm(pf, dim=(-2, -1))
    ref_unit = pf / ref_pnorm.clamp_min(1e-12)[:, None, None]
    ref_before = held.float()
    ref_out = beta * ref_before + (1.0 - beta) * ref_unit
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pnorm, ref_pnorm, rtol=1e-5, atol=1e-6)
    if need_cosine:
        ref_cos = (ref_unit * ref_before).sum(dim=(-2, -1)) / torch.linalg.vector_norm(ref_before, dim=(-2, -1)).clamp_min(1e-12)
        torch.testing.assert_close(cos, ref_cos, rtol=1e-5, atol=1e-6)
    else:
        assert cos is None


def test_oversized_3d_stack_chunks_identically_under_small_block_bytes(monkeypatch):
    """A 3D stack whose batch exceeds `BLOCK_BYTES` chunks inside `_step_block` and matches unchunked."""
    import usuitrack.optimizer

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_full = torch.nn.Parameter(torch.randn(7, 96, 128, device=device))
    w_chunk = torch.nn.Parameter(w_full.detach().clone())
    opt_full = UsuiTrack([w_full], lr=0.01, rank_fraction=RANK_FRACTION, diagnostics=True)
    monkeypatch.setattr(usuitrack.optimizer, "BLOCK_BYTES", 1)
    opt_chunk = UsuiTrack([w_chunk], lr=0.01, rank_fraction=RANK_FRACTION, diagnostics=True)
    for _ in range(3):
        g = torch.randn_like(w_full)
        w_full.grad, w_chunk.grad = g.clone(), g.clone()
        opt_full.step()
        opt_chunk.step()
    torch.testing.assert_close(w_chunk, w_full, rtol=1e-4, atol=1e-5)
    for key in ("frame", "moment", "ema_weight"):
        torch.testing.assert_close(opt_chunk.state[w_chunk][key], opt_full.state[w_full][key], rtol=1e-4, atol=1e-5)
    d_full, d_chunk = opt_full.pop_diagnostics(), opt_chunk.pop_diagnostics()
    for key in d_full:
        assert d_chunk[key] == pytest.approx(d_full[key], rel=1e-4, abs=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton write runs on CUDA")
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("side,bounds,fixed", [("right", (None, None), False), ("left", (None, 3.2), False), ("right", (3.3, 3.3), True)])
def test_the_cuda_write_lands_where_the_eager_write_lands(side, bounds, fixed, full):
    """Against the eager maths in fp32: fp32 weights take the same step up to the lift's
    TF32 error, and bf16 weights take it in expectation, within an ulp of it. In the full space
    there is no frame, and the direction is written oriented back."""
    from usuitrack.optimizer import Block, _write_eager
    from usuitrack.write import write_block

    torch.manual_seed(0)
    count, rows, cols, rank = 3, 200, 136, 40
    if full:
        # The full space takes the shorter side: tall on the input side, wide on the output side.
        rows, cols = (rows, cols) if side == "right" else (cols, rows)
        rank = min(rows, cols)
    length, other = (cols, rows) if side == "right" else (rows, cols)
    start = torch.randn(count, rows, cols, device="cuda") * 0.02
    frames = None if full else torch.linalg.qr(torch.randn(count, length, rank, device="cuda"))[0].bfloat16()
    direction = unit_polar(torch.randn(count, other, rank, device="cuda"))
    lr = 2e-2
    fixed_scale = lr * math.sqrt(rows / cols * rank) if fixed else None
    for dtype in (torch.float32, torch.bfloat16):
        params = [weight.to(dtype) for weight in start]
        before = torch.stack(params).float()
        expected = list(before.clone().unbind(0))
        block = Block([(p, None) for p in expected], side, rank, full)
        _write_eager(side, expected, direction, frames, lr, fixed_scale, bounds)
        expected = torch.stack(expected)
        step = expected - before
        write_block(params, block.pointer_table(params), side, direction, frames, lr, fixed_scale, bounds)
        written = torch.stack(params).float()
        if dtype is torch.float32:
            assert torch.linalg.vector_norm(written - expected) < 1e-3 * torch.linalg.vector_norm(step)
        else:
            assert abs(((written - before) * step).sum() / step.square().sum() - 1.0) < 2e-2
            ulp = expected.abs().bfloat16().float() * 2.0**-7
            # Native bf16 Tensor Core dots (7-bit mantissa, fp32 accumulate) on bf16 weights
            # stay well within 5e-3 of the step scale (0.13% measured).
            assert ((written - expected).abs() <= ulp * 1.01 + 5e-3 * step.abs().max()).all()
        if bounds[1] is not None:
            # Each member starts near 3.3, so the ceiling binds them all.
            torch.testing.assert_close(torch.linalg.vector_norm(written, dim=(-2, -1)), torch.full((count,), bounds[1], device="cuda"), rtol=1e-2 if dtype is torch.bfloat16 else 1e-5, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton write runs on CUDA")
def test_the_cuda_write_lands_a_sub_ulp_step_in_expectation():
    """A bf16 step of about a hundredth of an ulp moves each entry by a whole ulp with
    that probability, so the step survives on average rather than rounding away."""
    from usuitrack.optimizer import Block, _write_eager
    from usuitrack.write import write_block

    torch.manual_seed(0)
    count, rows, cols, rank = 4, 512, 384, 32
    start = (torch.randn(count, rows, cols, device="cuda") * 0.02).bfloat16()
    frames = torch.linalg.qr(torch.randn(count, cols, rank, device="cuda"))[0].bfloat16()
    direction = unit_polar(torch.randn(count, rows, rank, device="cuda"))
    before = start.float()
    expected = list(before.clone().unbind(0))
    _write_eager("right", expected, direction, frames, 1e-5, None, (None, None))
    step = torch.stack(expected) - before
    params = [weight.clone() for weight in start]
    write_block(params, Block([(p, None) for p in params], "right", rank, False).pointer_table(params), "right", direction, frames, 1e-5, None, (None, None))
    moved = torch.stack(params).float() - before
    # bf16's spacing at each entry, from its fp32 bits (bf16 is their top half).
    magnitude = before.abs()
    ulp = (magnitude.view(torch.int32) + (1 << 16)).view(torch.float32) - magnitude
    # Entries near zero take steps of many ulps, and at a power of two the spacing below is half.
    sub_ulp = (step.abs() < 0.5 * ulp) & (magnitude.view(torch.int32) & 0x7F0000 != 0)
    assert sub_ulp.float().mean() > 0.9
    expected_moves = (step.abs() / ulp)[sub_ulp].sum()
    assert abs((moved != 0)[sub_ulp].sum() / expected_moves - 1.0) < 0.05
    assert abs((moved * step).sum() / step.square().sum() - 1.0) < 0.1


def test_a_block_resumes_from_a_checkpoint_as_if_never_stopped():
    torch.manual_seed(2)
    first = [torch.nn.Parameter(torch.randn(ROWS, COLS)) for _ in range(3)]
    first_optimizer = UsuiTrack(first, lr=0.01, rank_fraction=RANK_FRACTION)
    _run(first, first_optimizer, 2)

    second = [torch.nn.Parameter(weight.detach().clone()) for weight in first]
    second_optimizer = UsuiTrack(second, lr=0.01, rank_fraction=RANK_FRACTION)
    second_optimizer.load_state_dict(copy.deepcopy(first_optimizer.state_dict()))
    for _ in range(2):
        for one, other in zip(first, second, strict=True):
            other.grad = torch.randn_like(one)
            one.grad = other.grad.clone()
        first_optimizer.step()
        second_optimizer.step()
    for one, other in zip(first, second, strict=True):
        torch.testing.assert_close(one, other, rtol=0, atol=0)


def test_the_frame_moves_from_the_very_first_update_after_its_fit():
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION)
    _run([weight], optimizer, 1)
    first = optimizer.state[weight]["frame"].clone()
    _run([weight], optimizer, 1)
    after = optimizer.state[weight]["frame"]
    assert float((after - first @ (first.mT @ after)).norm() / math.sqrt(RANK)) > 1e-3


def test_diagnostics_are_inert_until_enabled():
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer()
    _run(params, optimizer, 3)
    assert optimizer.diagnostics is None
    assert optimizer.pop_diagnostics() == {}


def test_every_read_is_published_sane_and_describes_itself():
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer(diagnostics=True)
    # Three steps: the first fits the frame, so frame motion only exists after it.
    _run(params, optimizer, 3)

    diagnostics = optimizer.pop_diagnostics()
    assert set(diagnostics) == set(READS)
    assert all(isinstance(value, float) and value == value for value in diagnostics.values()), diagnostics
    assert -1.0 <= diagnostics["grad_moment_cosine"] <= 1.0
    # Capture is the share of the gradient the frame holds, so it cannot exceed one.
    assert 0.0 < diagnostics["grad_capture"] <= 1.0 + 1e-6
    assert diagnostics["nonfinite_grads"] == 0.0


def test_relative_step_reads_the_whole_step_against_the_whole_weight():
    """In fp32 the parameters move by exactly `lr U`, so the read is the joint
    Frobenius ratio of every matrix's change, not a mean over matrices."""

    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer(diagnostics=True)
    optimizer.param_groups[0]["lr"] = 1e-1
    lone = torch.nn.Parameter(torch.randn(ROWS, COLS) * 3)
    optimizer.add_param_group({"params": [lone], "lr": 1e-1})
    all_params = [*params, lone]
    _run(all_params, optimizer, 2)
    optimizer.pop_diagnostics()

    before = [param.detach().clone() for param in all_params]
    _run(all_params, optimizer, 1)
    change = torch.stack([(param.detach() - old).norm() for param, old in zip(all_params, before, strict=True)])
    norm = torch.stack([param.detach().norm() for param in all_params])
    expected = change.square().sum().sqrt() / norm.square().sum().sqrt()
    assert optimizer.pop_diagnostics()["relative_step"] == pytest.approx(float(expected), rel=1e-4)


def test_pop_diagnostics_clears_the_window():
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer(diagnostics=True)
    _run(params, optimizer, 2)

    assert optimizer.pop_diagnostics()
    assert optimizer.pop_diagnostics() == {}
    _run(params, optimizer, 1)
    assert optimizer.pop_diagnostics()


def test_nonfinite_gradients_are_counted_and_sanitized():
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer(diagnostics=True)
    _run(params, optimizer, 2)
    optimizer.pop_diagnostics()

    for param in params:
        param.grad = torch.randn_like(param)
    params[0].grad[0, 0] = float("nan")
    optimizer.step()

    drained = optimizer.pop_diagnostics()
    assert drained["nonfinite_grads"] == 1.0
    # The bad gradient is flagged, not allowed to take the window's means to NaN.
    assert math.isfinite(drained["grad_capture"])
    assert torch.isfinite(params[0]).all()


def test_diagnostics_do_not_change_the_trajectory():
    torch.manual_seed(0)
    quiet_params, quiet = _two_matrix_optimizer()
    torch.manual_seed(0)
    loud_params, loud = _two_matrix_optimizer(diagnostics=True)

    torch.manual_seed(1)
    _run(quiet_params, quiet, 4)
    torch.manual_seed(1)
    _run(loud_params, loud, 4)
    for quiet_param, loud_param in zip(quiet_params, loud_params, strict=True):
        assert torch.equal(quiet_param, loud_param)


def test_agreement_reads_the_moment_before_this_step_not_after():
    """On a first step the prior moment is zero, so a cosine against the
    post-blend moment would report perfect agreement with no history."""
    torch.manual_seed(0)
    params, optimizer = _two_matrix_optimizer(diagnostics=True)
    _run(params, optimizer, 1)
    assert abs(optimizer.pop_diagnostics()["grad_moment_cosine"]) < 1e-6


def test_the_trust_rule_refuses_a_zero_matrix():
    """SPEC step 5: the step is sized against `||W||`, so a zero matrix would never move."""

    with pytest.raises(ValueError, match="zero matrix"):
        UsuiTrack([torch.nn.Parameter(torch.randn(ROWS, COLS)), torch.nn.Parameter(torch.zeros(ROWS, COLS))], rank_fraction=RANK_FRACTION)


@pytest.mark.parametrize("release", [False, True])
def test_a_zero_or_non_finite_first_gradient_fits_an_orthonormal_frame_and_moves_nothing(release):
    """Zero or non-finite first gradient leaves the random orthonormal frame intact
    and writes nothing."""

    torch.manual_seed(0)
    base = torch.randn(ROWS, COLS)
    for empty in (torch.zeros(ROWS, COLS), torch.full((ROWS, COLS), float("nan"))):
        weight = torch.nn.Parameter(base.clone())
        optimizer = UsuiTrack([weight], lr=0.01, rank_fraction=RANK_FRACTION, release_matrix_grads=release)
        if release:
            _backward(weight, empty)
        else:
            weight.grad = empty.clone()
        optimizer.step()
        basis = optimizer.state[weight]["frame"]
        torch.testing.assert_close(basis.mT @ basis, torch.eye(basis.shape[-1]), atol=1e-5, rtol=0)
        assert torch.equal(weight, base)


def test_random_frames_are_drawn_at_build_orthonormal_and_reproducible():
    """Every tracked matrix holds a random orthonormal frame before its first
    gradient, drawn from a private generator, so the same build draws the same
    frames and training's random stream never shifts (SPEC "Frame initialization")."""

    def build():
        weights = [torch.nn.Parameter(torch.zeros(ROWS, COLS)), torch.nn.Parameter(torch.zeros(COLS, ROWS))]
        return weights, UsuiTrack([{"params": weights, "step_rule": "fixed"}], rank_fraction=RANK_FRACTION)

    torch.manual_seed(0)
    untouched = torch.rand(4)
    torch.manual_seed(0)
    weights, optimizer = build()
    assert torch.equal(torch.rand(4), untouched)
    frames = [optimizer.state[weight]["frame"] for weight in weights]
    for weight, basis in zip(weights, frames, strict=True):
        side = optimizer.param_groups[0]["side"]
        assert tuple(basis.shape) == (frame.orient(weight, side).shape[1], frame.rank(weight.shape, RANK_FRACTION))
        torch.testing.assert_close(basis.mT @ basis, torch.eye(basis.shape[-1]), atol=1e-5, rtol=0)
    again_weights, again = build()
    assert all(torch.equal(basis, again.state[weight]["frame"]) for weight, basis in zip(again_weights, frames, strict=True))


def test_a_load_without_state_keeps_a_random_frame():
    """A param the checkpoint holds no state for still gets a drawn frame after load."""

    weight = torch.nn.Parameter(torch.zeros(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [weight], "step_rule": "fixed"}], rank_fraction=RANK_FRACTION)
    optimizer.load_state_dict({"state": {}, "param_groups": optimizer.state_dict()["param_groups"]})
    basis = optimizer.state[weight]["frame"]
    torch.testing.assert_close(basis.mT @ basis, torch.eye(basis.shape[-1]), atol=1e-5, rtol=0)


def _fixed_size(shape):
    """SPEC step 5, fixed rule: the norm of a step whose moment fills its rank."""

    rows, cols = shape
    return math.sqrt(max(1.0, rows / cols) * frame.rank(torch.Size(shape), RANK_FRACTION))


@pytest.mark.parametrize("shape", [(ROWS, COLS), (COLS, ROWS), (512, 32), (32, 512)])
@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_a_fixed_step_is_sized_by_the_shape_and_not_by_the_weight(shape, scale):
    torch.manual_seed(0)
    lr = 1e-2
    weight = torch.nn.Parameter(scale * torch.randn(*shape))
    before = weight.detach().clone()
    optimizer = UsuiTrack([{"params": [weight], "step_rule": "fixed"}], lr=lr, rank_fraction=RANK_FRACTION)
    weight.grad = torch.randn(*shape)
    optimizer.step()
    assert (before - weight.detach()).norm().item() == pytest.approx(lr * _fixed_size(shape), rel=0.1)


def test_a_zero_matrix_moves_under_the_fixed_rule_from_its_first_nonzero_gradient():
    torch.manual_seed(0)
    lr = 1e-2
    weight = torch.nn.Parameter(torch.zeros(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [weight], "step_rule": "fixed"}], lr=lr, rank_fraction=RANK_FRACTION)
    weight.grad = torch.zeros(ROWS, COLS)
    optimizer.step()
    assert torch.equal(weight, torch.zeros(ROWS, COLS))
    weight.grad = torch.randn(ROWS, COLS)
    optimizer.step()
    assert weight.detach().norm().item() == pytest.approx(lr * _fixed_size((ROWS, COLS)), rel=0.1)


def test_the_trust_rule_is_the_default_and_the_fixed_rule_changes_only_the_size():
    torch.manual_seed(0)
    base = torch.randn(ROWS, COLS)
    gradients = [torch.randn(ROWS, COLS) for _ in range(3)]
    ran = {}
    for rule in (None, "trust", "fixed"):
        weight = torch.nn.Parameter(base.clone())
        group = {"params": [weight], **({} if rule is None else {"step_rule": rule})}
        optimizer = UsuiTrack([group], lr=0.01, rank_fraction=RANK_FRACTION)
        for gradient in gradients:
            weight.grad = gradient.clone()
            optimizer.step()
        ran[rule] = (weight.detach(), optimizer.state[weight]["frame"].clone())
    assert torch.equal(ran[None][0], ran["trust"][0])
    assert not torch.equal(ran[None][0], ran["fixed"][0])
    # The direction is the same, so the frames (which read only gradients) agree.
    # They need not be bitwise equal: the weights differ, but nothing reads them.
    assert torch.equal(ran[None][1], ran["fixed"][1])


def test_groups_with_different_rules_step_by_their_own_in_one_optimizer():
    torch.manual_seed(0)
    lr = 1e-2
    trusted = torch.nn.Parameter(30 * torch.randn(ROWS, COLS))
    fixed = torch.nn.Parameter(30 * torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [trusted]}, {"params": [fixed], "step_rule": "fixed"}], lr=lr, rank_fraction=RANK_FRACTION)
    before = [trusted.detach().clone(), fixed.detach().clone()]
    for param in (trusted, fixed):
        param.grad = torch.randn(ROWS, COLS)
    optimizer.step()
    trusted_step = (before[0] - trusted.detach()).norm().item()
    fixed_step = (before[1] - fixed.detach()).norm().item()
    assert trusted_step == pytest.approx(lr * before[0].norm().item(), rel=0.1)
    assert fixed_step == pytest.approx(lr * _fixed_size((ROWS, COLS)), rel=0.1)


def test_an_unknown_step_rule_is_refused():
    with pytest.raises(ValueError, match="step_rule"):
        UsuiTrack([{"params": [torch.nn.Parameter(torch.randn(ROWS, COLS))], "step_rule": "relative"}])


def test_the_step_rule_survives_a_checkpoint_round_trip():
    saved_from = UsuiTrack([{"params": [torch.nn.Parameter(torch.randn(ROWS, COLS))], "step_rule": "fixed"}], rank_fraction=RANK_FRACTION)
    restored = UsuiTrack([{"params": [torch.nn.Parameter(torch.randn(ROWS, COLS))]}], rank_fraction=RANK_FRACTION)
    restored.load_state_dict(saved_from.state_dict())
    assert restored.param_groups[0]["step_rule"] == "fixed"


def test_relative_step_stays_the_change_over_the_weight_under_the_fixed_rule():
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [weight], "step_rule": "fixed"}], lr=0.01, rank_fraction=RANK_FRACTION, diagnostics=True)
    before = weight.detach().clone()
    weight.grad = torch.randn(ROWS, COLS)
    optimizer.step()
    expected = (weight.detach() - before).norm() / weight.detach().norm()
    assert optimizer.pop_diagnostics()["relative_step"] == pytest.approx(float(expected), rel=1e-4)


def test_equal_bounds_pin_the_norm_and_the_step_stays_relative():
    torch.manual_seed(0)
    lr = 1e-2
    pin = 7.0
    weight = torch.nn.Parameter(3.0 * torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [weight], "norm_bounds": (pin, pin)}], lr=lr, rank_fraction=RANK_FRACTION)
    for _ in range(20):
        before = weight.detach().clone()
        weight.grad = torch.randn(ROWS, COLS)
        optimizer.step()
        assert weight.detach().norm().item() == pytest.approx(pin, rel=1e-5)
    # After the first write the norm is the pin's, so the trust step is `lr` against it.
    assert (weight.detach() - before).norm().item() / pin == pytest.approx(lr, rel=0.15)


def test_a_ceiling_caps_growth_and_a_floor_holds_against_shrinkage():
    torch.manual_seed(0)
    gradients = [torch.randn(ROWS, COLS) for _ in range(30)]
    for multiples, shrink in (((None, 1.1), False), ((0.9, None), True)):
        weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
        start = weight.detach().norm().item()
        bounds = tuple(None if multiple is None else multiple * start for multiple in multiples)
        optimizer = UsuiTrack([{"params": [weight], "norm_bounds": bounds}], lr=0.05, rank_fraction=RANK_FRACTION)
        for gradient in gradients:
            weight.grad = weight.detach().clone() if shrink else gradient.clone()
            optimizer.step()
        low, high = bounds
        if high is not None:
            assert weight.detach().norm().item() == pytest.approx(high, rel=1e-5)  # unbounded, these steps grow it past 1.1x
        if low is not None:
            assert weight.detach().norm().item() == pytest.approx(low, rel=1e-5)  # unbounded, aligned steps shrink it below 0.9x


def test_bounds_that_do_not_bind_leave_the_write_unchanged():
    torch.manual_seed(0)
    base = torch.randn(ROWS, COLS)
    gradients = [torch.randn(ROWS, COLS) for _ in range(3)]
    ran = []
    for group in ({}, {"norm_bounds": (None, None)}, {"norm_bounds": (1.0, 1e4)}):
        weight = torch.nn.Parameter(base.clone())
        optimizer = UsuiTrack([{"params": [weight], **group}], lr=0.01, rank_fraction=RANK_FRACTION)
        for gradient in gradients:
            weight.grad = gradient.clone()
            optimizer.step()
        ran.append(weight.detach())
    assert all(torch.equal(ran[0], other) for other in ran[1:])


def test_a_zero_matrix_is_bounded_under_the_fixed_rule():
    """A floor lifts a zero matrix's first nonzero write onto it; a zero write, zero
    weight and zero gradient, has no direction to lift along and stays zero."""

    torch.manual_seed(0)
    for bounds, expected in (((None, 0.01), 0.01), ((0.5, 2.0), 0.5)):
        weight = torch.nn.Parameter(torch.zeros(ROWS, COLS))
        optimizer = UsuiTrack([{"params": [weight], "step_rule": "fixed", "norm_bounds": bounds}],
                              lr=1e-2, rank_fraction=RANK_FRACTION)
        weight.grad = torch.zeros(ROWS, COLS)
        optimizer.step()
        assert torch.equal(weight, torch.zeros(ROWS, COLS))
        weight.grad = torch.randn(ROWS, COLS)
        optimizer.step()
        assert weight.detach().norm().item() == pytest.approx(expected, rel=1e-5)  # unbounded, the step is about 0.4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton write runs on CUDA")
def test_the_cuda_write_leaves_a_zero_write_at_zero_under_a_floor():
    from usuitrack.optimizer import Block
    from usuitrack.write import write_block

    rows, cols, rank = 200, 136, 40
    frames = torch.linalg.qr(torch.randn(1, cols, rank, device="cuda"))[0].bfloat16()
    direction = torch.zeros(1, rows, rank, device="cuda")
    for dtype in (torch.float32, torch.bfloat16):
        params = [torch.zeros(rows, cols, device="cuda", dtype=dtype)]
        write_block(params, Block([(p, None) for p in params], "right", rank, False).pointer_table(params), "right", direction, frames, 1e-2, 1e-2, (0.5, 2.0))
        assert torch.equal(params[0], torch.zeros_like(params[0]))


def test_trust_groups_build_on_the_meta_device():
    UsuiTrack([torch.nn.Parameter(torch.empty(ROWS, COLS, device="meta"))], rank_fraction=RANK_FRACTION)


def test_a_load_keeps_the_configured_bounds():
    """`norm_bounds` is configuration, not state: a load keeps the configured ones."""

    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(ROWS, COLS))
    optimizer = UsuiTrack([{"params": [weight]}], rank_fraction=RANK_FRACTION)
    weight.grad = torch.randn(ROWS, COLS)
    optimizer.step()
    checkpoint = optimizer.state_dict()
    checkpoint["param_groups"][0]["norm_bounds"] = (1.0, 1.0)
    restored_weight = torch.nn.Parameter(weight.detach().clone())
    restored = UsuiTrack([{"params": [restored_weight], "norm_bounds": (None, 3.0)}], rank_fraction=RANK_FRACTION)
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["norm_bounds"] == (None, 3.0)
    restored_weight.grad = torch.randn(ROWS, COLS)
    restored.step()
    assert restored_weight.detach().norm().item() == pytest.approx(3.0, rel=1e-5)


def test_bounds_refuse_malformed_settings():
    for bounds in ((2.0, 1.0), (0.0, 1.0), (1.0,), "pin", (None, -1.0), (True, None)):
        with pytest.raises(ValueError, match="norm_bounds"):
            UsuiTrack([{"params": [torch.nn.Parameter(torch.randn(ROWS, COLS))], "norm_bounds": bounds}])


@pytest.mark.parametrize("shape,rank_fraction,step_rule", [
    ((4, 32, 96), 0.1, "fixed"),   # full space (r = 32)
    ((3, 160, 192), 0.1, "trust"),  # tracked, trust rule
    ((3, 160, 192), 0.1, "fixed"),  # tracked, fixed rule
])
def test_stacked_3d_matches_separate_2d_matrices(shape, rank_fraction, step_rule):
    """A 3D `[k, m, n]` parameter steps each `[m, n]` slice identically to `k` separate 2D parameters,
    including per-slice norm bounds and checkpoint round-trip."""

    k, m, n = shape
    torch.manual_seed(0)
    base = torch.randn(k, m, n)
    grads = [torch.randn(k, m, n) for _ in range(4)]
    ceiling = float(math.sqrt(m))
    stacked = torch.nn.Parameter(base.clone())
    separate = [torch.nn.Parameter(base[i].clone()) for i in range(k)]
    opt_stack = UsuiTrack([{"params": [stacked], "step_rule": step_rule, "norm_bounds": (None, ceiling)}],
                          lr=0.05, rank_fraction=rank_fraction, diagnostics=True)
    opt_sep = UsuiTrack([{"params": separate, "step_rule": step_rule, "norm_bounds": (None, ceiling)}],
                        lr=0.05, rank_fraction=rank_fraction, diagnostics=True)
    for step, g in enumerate(grads):
        stacked.grad = g.clone()
        for p, gi in zip(separate, g.unbind(0), strict=True):
            p.grad = gi.clone()
        opt_stack.step()
        opt_sep.step()
        if step == 1:
            saved = copy.deepcopy(opt_stack.state_dict())
            restored_p = torch.nn.Parameter(stacked.detach().clone())
            opt_restored = UsuiTrack([{"params": [restored_p], "step_rule": step_rule, "norm_bounds": (None, ceiling)}],
                                     lr=0.05, rank_fraction=rank_fraction)
            opt_restored.load_state_dict(saved)
        elif step > 1:
            restored_p.grad = g.clone()
            opt_restored.step()
    for i in range(k):
        torch.testing.assert_close(stacked.detach()[i], separate[i].detach(), rtol=1e-4, atol=1e-4)
        assert stacked.detach()[i].norm().item() <= ceiling * (1 + 1e-4)
    torch.testing.assert_close(stacked.detach(), restored_p.detach(), rtol=1e-5, atol=1e-5)
    assert opt_stack.pop_diagnostics()["relative_step"] == pytest.approx(opt_sep.pop_diagnostics()["relative_step"], rel=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA write test")
@pytest.mark.parametrize("shape", [(6, 128, 1152), (3, 160, 192)])  # full space and tracked
def test_stacked_3d_matches_separate_2d_on_cuda(shape):
    """CUDA Triton write matches separate 2D params slice-for-slice (fp32 exact, bf16 bounded) and follows
    `param.data` replacement."""

    k, m, n = shape
    torch.manual_seed(0)
    ceiling = math.sqrt(m)
    base = torch.randn(k, m, n, device="cuda") * (n**-0.5)
    grads = [torch.randn(k, m, n, device="cuda") for _ in range(3)]
    stacked = torch.nn.Parameter(base.clone())
    separate = [torch.nn.Parameter(base[i].clone()) for i in range(k)]
    opt_stack = UsuiTrack([{"params": [stacked], "step_rule": "fixed", "norm_bounds": (None, ceiling)}],
                          lr=0.05, rank_fraction=0.1)
    opt_sep = UsuiTrack([{"params": separate, "step_rule": "fixed", "norm_bounds": (None, ceiling)}],
                        lr=0.05, rank_fraction=0.1)
    for g in grads:
        stacked.grad = g.clone()
        for p, gi in zip(separate, g.unbind(0), strict=True):
            p.grad = gi.clone()
        opt_stack.step()
        opt_sep.step()
    for i in range(k):
        torch.testing.assert_close(stacked.detach()[i], separate[i].detach(), rtol=1e-4, atol=1e-4)
        assert stacked.detach()[i].norm().item() <= ceiling * (1 + 1e-4)

    # Replacing param.data still writes into the live storage (no stale unbind views).
    replacement = base.clone()
    stacked.data = replacement
    stacked.grad = grads[0].clone()
    opt_stack.step()
    assert not torch.equal(stacked.detach(), base)

    # bf16 stochastic write stays bounded per slice.
    bf = torch.nn.Parameter(base.bfloat16())
    opt_bf = UsuiTrack([{"params": [bf], "step_rule": "fixed", "norm_bounds": (None, ceiling)}],
                       lr=0.05, rank_fraction=0.1)
    for g in grads:
        bf.grad = g.bfloat16()
        opt_bf.step()
    norms = torch.linalg.vector_norm(bf.detach().float(), dim=(-2, -1))
    assert (norms <= ceiling * 1.005).all() and (norms > 0).all()


def test_stacked_3d_partial_block_and_invalid_shapes():
    for bad in ((0, 32, 32), (3, 0, 32), (3, 32, 0)):
        with pytest.raises(ValueError, match="shape"):
            UsuiTrack([torch.nn.Parameter(torch.randn(*bad))])
    with pytest.raises(ValueError, match="65535"):
        UsuiTrack([torch.nn.Parameter(torch.empty(65536, 2, 2, device="meta"))])
    partial_zero = torch.randn(3, 32, 32)
    partial_zero[1].zero_()
    with pytest.raises(ValueError, match="zero matrix"):
        UsuiTrack([{"params": [torch.nn.Parameter(partial_zero)], "step_rule": "trust"}])
    # Two 3D stacks sharing one block where only the second steps exercises partial-block indexing.
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(2, 32, 64))
    b = torch.nn.Parameter(torch.randn(2, 32, 64))
    a_before, b_before = a.detach().clone(), b.detach().clone()
    opt = UsuiTrack([{"params": [a, b], "step_rule": "fixed", "norm_bounds": (None, 4.0)}],
                    lr=0.05, rank_fraction=0.1, diagnostics=True)
    b.grad = torch.randn_like(b)
    opt.step()
    assert torch.equal(a.detach(), a_before) and not torch.equal(b.detach(), b_before)
    # Full-space matrices have no tracked frame and do not publish grad_capture.
    drained = opt.pop_diagnostics()
    assert "grad_capture" not in drained and "relative_step" in drained
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="float64"):
            UsuiTrack([torch.nn.Parameter(torch.randn(32, 32, device="cuda", dtype=torch.float64))])
