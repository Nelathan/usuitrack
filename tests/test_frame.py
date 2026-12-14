import math

import pytest
import torch

from usuitrack import frame

# RANK_FRACTION is chosen so (ROWS, COLS) runs at exactly RANK, below the cap.
ROWS, COLS, RANK = 256, 160, 32
RANK_FRACTION = RANK / math.sqrt(ROWS * COLS)


def _horizontal_tangent(q: torch.Tensor) -> torch.Tensor:
    tangent = torch.randn_like(q)
    return tangent - q @ (q.mT @ tangent)


def test_draw_is_orthonormal_and_leaves_training_random_stream_alone():
    """Random frames come from a private generator, so training's random stream never shifts."""
    torch.manual_seed(0)
    untouched = torch.rand(4)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    q = frame.draw(COLS, RANK, gen, torch.float32)
    assert tuple(q.shape) == (COLS, RANK)
    torch.testing.assert_close(q.mT @ q, torch.eye(RANK), atol=1e-5, rtol=0)
    assert torch.equal(torch.rand(4), untouched)


def test_follow_is_blind_to_the_aims_scale():
    """The horizontal tangent is normalized before Newton-Schulz, so a gradient
    of tiny entries (a matrix behind a gate still near zero) turns the frame
    like any other."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    gradient = torch.randn(ROWS, COLS)
    moment = torch.randn(ROWS, RANK)
    _projected, aim = frame.project_and_aim(gradient, q, moment)
    _projected, tiny = frame.project_and_aim(1e-12 * gradient, q, moment)
    _projected, huge = frame.project_and_aim(1e12 * gradient, q, moment)
    ref = frame.follow(q, aim).frame
    torch.testing.assert_close(frame.follow(q, tiny).frame, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(frame.follow(q, huge).frame, ref, rtol=1e-4, atol=1e-5)


def test_a_frame_spanning_a_low_rank_gradient_is_a_fixed_point():
    """When `G` lies wholly inside `Q`, `G^T (G Q)` lands inside `Q` and the frame holds."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    gradient = torch.randn(ROWS, RANK) @ q.mT
    projected, aim = frame.project_and_aim(gradient, q, gradient @ q)
    assert projected.shape == (ROWS, RANK)
    moved = frame.follow(q, aim)
    assert float((moved.frame - q @ (q.mT @ moved.frame)).norm()) < 1e-4
    torch.testing.assert_close(moved.frame, q, atol=1e-3, rtol=0)


def test_the_followed_frame_is_orthonormal_however_far_the_moment_has_grown():
    """Newton-Schulz alone lands a few percent off orthonormal; the retraction finishes it."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    for scale in (0.05, 1.0, 3.0):
        moved = frame.follow(q, scale * torch.randn(COLS, RANK))
        torch.testing.assert_close(moved.frame.mT @ moved.frame, torch.eye(RANK), atol=1e-3, rtol=0)


def test_planes_the_aim_does_not_leave_hold_still():
    """A moment with two directions outside the span moves two planes; the rest of the frame stays put."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    low_rank = 0.1 * _horizontal_tangent(q)[:, :2] @ torch.randn(2, RANK)
    moved = frame.follow(q, low_rank).frame
    away = moved - q @ (q.mT @ moved)
    assert float(away.norm()) > 1e-2
    assert torch.linalg.matrix_rank(away, atol=1e-4) == 2


def test_a_horizontal_move_carries_no_rotation_until_bf16_storage_adds_one():
    """A horizontal moment moves the frame with a symmetric overlap, so there is
    no in-span rotation to carry the moment by in fp32; bf16 storage adds one.
    Taken at a per-step angle of ~0.02, the size the twin moves by: the
    rotation comes from one retraction of the overlap, exact only at small angles."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    horizontal = 0.002 * _horizontal_tangent(q)
    torch.testing.assert_close(frame.follow(q, horizontal).rotation, torch.eye(RANK), atol=1e-4, rtol=0)

    rotation = frame.follow(q.bfloat16(), horizontal).rotation
    torch.testing.assert_close(rotation.mT @ rotation, torch.eye(RANK), atol=1e-3, rtol=0)
    assert float((rotation - rotation.mT).abs().max()) > 1e-4


def test_the_frame_settles_on_a_held_gradients_leading_eigenspace():
    """Followed under one gradient with the persistence aim `G^T M`, from a
    random start, the frame converges to the top `r` eigenspace of its Gram."""
    torch.manual_seed(0)
    spectrum = torch.cat([torch.full((RANK,), 3.0), torch.linspace(1.0, 0.1, COLS - RANK)])
    basis = torch.linalg.qr(torch.randn(COLS, COLS))[0]
    gradient = torch.randn(ROWS, COLS) @ basis @ torch.diag(spectrum) @ basis.mT
    top = torch.linalg.eigh(gradient.mT @ gradient).eigenvectors[:, -RANK:]
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    moment = torch.zeros(ROWS, RANK)
    for _ in range(250):
        projected, aim = frame.project_and_aim(gradient, q, moment)
        moment = 0.9 * moment + 0.1 * projected / projected.norm()
        moved = frame.follow(q, aim)
        q = moved.frame
        moment = moment @ moved.rotation
    assert float((top.mT @ q).norm().square()) / RANK > 0.99


def test_follow_stays_orthonormal_over_many_bf16_and_rank_deficient_steps():
    """The exact `r x r` Gram `G_T` corrects bf16 drift every step and keeps
    zero planes of a rank-deficient aim orthonormal without leakage."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0].bfloat16()
    for _ in range(50):
        low_rank = torch.randn(COLS, 8) @ torch.randn(8, RANK)
        q = frame.follow(q, low_rank).frame
    err = (q.float().mT @ q.float() - torch.eye(RANK)).norm() / math.sqrt(RANK)
    assert float(err) < 5e-3


def test_rank_is_a_fraction_of_the_size_to_the_nearest_32_or_the_full_space():
    """A rank of half the shorter side or more takes all of it: (2048, 64) asks for 32 planes at 0.05,
    reaching half of 64, and steps in its 64; (4608, 768) stays tracked at 192 at 0.1. Large matrices
    scale cleanly past 256 without a hard rank ceiling."""
    assert frame.rank(torch.Size((1024, 1024)), 0.1) == 96
    assert frame.rank(torch.Size((1024, 1024)), 0.05) == 64
    assert frame.rank(torch.Size((4608, 1024)), 0.1) == 224
    assert frame.rank(torch.Size((1024, 4608)), 0.05) == 96
    assert frame.rank(torch.Size((8192, 8192)), 0.05) == 416
    assert frame.rank(torch.Size((18432, 5120)), 0.05) == 480
    assert frame.rank(torch.Size((2048, 64)), 0.05) == 64
    assert frame.rank(torch.Size((2048, 68)), 0.05) == 32
    assert frame.rank(torch.Size((64, 64)), 0.05) == 64
    assert frame.rank(torch.Size((96, 96)), 0.05) == 32
    assert frame.rank(torch.Size((8192, 128)), 0.05) == 128
    assert frame.rank(torch.Size((8192, 160)), 0.05) == 64
    assert frame.rank(torch.Size((4608, 768)), 0.1) == 192
    assert frame.rank(torch.Size((20000, 520)), 0.5) == 520
    assert frame.rank(torch.Size((64, 1)), 0.1) == 1


def test_follow_is_orthonormal_at_large_angles_and_rank_deficient_tangents():
    """`cos(eta) Q + sin(eta) U_H` with 2-step retraction stays fp32-orthonormal
    and keeps `R_s` orthogonal for full-rank and rank-deficient tangents up to
    `eta = 0.45`, both scalar and per-frame batched."""
    torch.manual_seed(0)
    eye = torch.eye(RANK)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    for rank_h in (RANK, 8, 1):
        aim = torch.randn(COLS, rank_h) @ torch.randn(rank_h, RANK)
        for eta in (0.07, 0.30, 0.45):
            moved = frame.follow(q, aim, eta)
            torch.testing.assert_close(moved.frame.mT @ moved.frame, eye, atol=1e-5, rtol=0)
            torch.testing.assert_close(moved.rotation.mT @ moved.rotation, eye, atol=1e-5, rtol=0)
            speed = float((moved.frame - q @ (q.mT @ moved.frame)).norm()) / math.sqrt(RANK)
            assert speed == pytest.approx(math.sin(eta) * math.sqrt(rank_h / RANK), rel=2e-2)

    # Batched per-frame tensor `eta` matches solo calls.
    qs = torch.stack([torch.linalg.qr(torch.randn(COLS, RANK))[0] for _ in range(3)])
    aims = torch.randn(3, COLS, RANK)
    etas = torch.tensor([0.07, 0.18, 0.30])
    batched = frame.follow(qs, aims, etas)
    for i in range(3):
        solo = frame.follow(qs[i], aims[i], float(etas[i]))
        torch.testing.assert_close(batched.frame[i], solo.frame, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(batched.rotation[i], solo.rotation, atol=1e-5, rtol=1e-4)


def test_follow_eta_scales_by_coherence_relative_to_beta_noise_floor():
    """`follow_eta` hits `eta_max` on coherent signal, equals `eta_base` at the
    exact white-noise floor `sqrt((1 - beta) / (1 + beta))` for every `beta`,
    and returns `0` on a zero moment."""
    torch.manual_seed(0)
    unit = torch.randn(ROWS, RANK)
    unit = unit / unit.norm()
    for beta in (0.0, 0.5, 0.9, 0.95, 0.98):
        noise_floor = math.sqrt((1.0 - beta) / (1.0 + beta))
        w = torch.tensor(0.6)
        # At the white-noise floor, eta == eta_base regardless of beta.
        eta_noise = frame.follow_eta(unit * (w * noise_floor), w, beta, eta_base=0.07, eta_max=0.30)
        assert float(eta_noise) == pytest.approx(0.07, rel=1e-5)
        # Fully coherent moment (||M|| / w == 1) saturates at eta_max (except beta=0 where noise_floor=1).
        eta_coh = frame.follow_eta(unit * w, w, beta, eta_base=0.07, eta_max=0.30)
        expected = min(0.07 / noise_floor, 0.30)
        assert float(eta_coh) == pytest.approx(expected, rel=1e-5)
        # Zero moment gives zero angle.
        assert float(frame.follow_eta(torch.zeros_like(unit), w, beta)) == 0.0


def test_soft_gate_matches_exact_spectral_formula_and_is_basis_equivariant():
    """`soft_gate` matches exact `0.5 * (I + S (S^2 + tau^2 I)^{-1/2})` without `eigh`,
    returns `0.5 * I` on zero input, and transforms equivariantly under `O(r)`."""
    torch.manual_seed(0)
    eye = torch.eye(RANK)
    torch.testing.assert_close(frame.soft_gate(torch.zeros(RANK, RANK)), 0.5 * eye, atol=1e-6, rtol=0)

    a = torch.randn(3, RANK, RANK)
    s = 0.5 * (a + a.mT)
    s[2].zero_()
    d = frame.soft_gate(s)
    assert d.shape == (3, RANK, RANK)
    torch.testing.assert_close(d, d.mT, atol=1e-5, rtol=0)
    torch.testing.assert_close(d[2], 0.5 * eye, atol=1e-6, rtol=0)
    for i in range(2):
        rms = s[i].square().mean().sqrt()
        tau = max(0.5 * float(rms), 1e-6)
        evals, evecs = torch.linalg.eigh(s[i])
        expected = evecs @ torch.diag(0.5 * (1.0 + evals / torch.sqrt(evals.square() + tau * tau))) @ evecs.T
        torch.testing.assert_close(d[i], expected, atol=1e-4, rtol=1e-4)

    # Scale invariance down to tiny ||S||_F (even at high rank r=256 where an absolute tau floor would bias D).
    torch.testing.assert_close(frame.soft_gate(1e-12 * s[0]), d[0], atol=1e-5, rtol=1e-4)

    # Exact O(r) gauge equivariance: D(H^T S H) == H^T D(S) H.
    h = torch.linalg.qr(torch.randn(RANK, RANK))[0]
    torch.testing.assert_close(frame.soft_gate(h.T @ s[0] @ h), h.T @ d[0] @ h, atol=1e-5, rtol=1e-4)

    # High-rank (r=256) heavy-tailed spectrum stays within 5e-3 of exact eigh and bounded in [0, 1].
    q256 = torch.linalg.qr(torch.randn(256, 256))[0]
    eigs256 = torch.linspace(1.0, -0.5, 256) * (torch.arange(1, 257).float() ** -0.7)
    s256 = q256 @ torch.diag(eigs256) @ q256.T
    tau256 = 0.5 * float(s256.square().mean().sqrt())
    expected256 = q256 @ torch.diag(0.5 * (1.0 + eigs256 / torch.sqrt(eigs256.square() + tau256 * tau256))) @ q256.T
    d256 = frame.soft_gate(1e-6 * s256)
    torch.testing.assert_close(d256, expected256, atol=5e-3, rtol=0)
    d256_eigs = torch.linalg.eigvalsh(d256)
    assert float(d256_eigs.min()) > -1e-3 and float(d256_eigs.max()) < 1.0 + 1e-3


def test_follow_with_speed_matrix_modulates_modes_and_stays_orthonormal():
    """Post-polar speed matrix `D` brakes `D = 0` modes to zero motion while moving
    `D = 1` modes at `sin(eta)`, preserves Stiefel orthonormality and orthogonal `R_s`,
    and transforms equivariantly under `Q -> Q H`."""
    torch.manual_seed(0)
    eye = torch.eye(RANK)
    q = torch.linalg.qr(torch.randn(COLS, RANK))[0]
    aim = _horizontal_tangent(q)
    # Half persistent (D=1), half held/bouncing (D=0) in a rotated mode basis.
    basis = torch.linalg.qr(torch.randn(RANK, RANK))[0]
    eigs = torch.cat([torch.ones(RANK // 2), torch.zeros(RANK // 2)])
    speed = basis @ torch.diag(eigs) @ basis.T
    eta = 0.25

    moved = frame.follow(q, aim, eta, speed=speed)
    torch.testing.assert_close(moved.frame.mT @ moved.frame, eye, atol=1e-5, rtol=0)
    torch.testing.assert_close(moved.rotation.mT @ moved.rotation, eye, atol=1e-5, rtol=0)
    # Only the half of planes with D=1 move: RMS per-plane turn is sin(eta) / sqrt(2).
    away = moved.frame - q @ (q.mT @ moved.frame)
    turn = float(away.norm()) / math.sqrt(RANK)
    assert turn == pytest.approx(math.sin(eta) / math.sqrt(2.0), rel=2e-2)
    # Held modes (last RANK//2 columns in `basis`) stay inside Q's span.
    held_away = away @ basis[:, RANK // 2 :]
    assert float(held_away.norm()) < 1e-4

    # Gauge equivariance under Q -> Q H, A -> A H, D -> H^T D H.
    h = torch.linalg.qr(torch.randn(RANK, RANK))[0]
    rotated = frame.follow(q @ h, aim @ h, eta, speed=h.T @ speed @ h)
    torch.testing.assert_close(rotated.frame, moved.frame @ h, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton Gram kernel runs on CUDA")
@pytest.mark.parametrize("rank", [32, 128])
def test_cuda_soft_gate_and_follow_match_cpu(rank):
    """CUDA Triton `gram_polynomial` (both in-register `r<=64` and multi-CTA `r>64`)
    inside `soft_gate` and `follow(..., speed=D)` matches CPU fp32."""
    torch.manual_seed(0)
    cols = rank * 4
    q_cpu = torch.stack([torch.linalg.qr(torch.randn(cols, rank))[0] for _ in range(2)])
    aim_cpu = torch.randn(2, cols, rank)
    raw_s = torch.randn(2, rank, rank)
    s_cpu = 0.5 * (raw_s + raw_s.mT)
    s_cpu[1].zero_()
    etas_cpu = torch.tensor([0.12, 0.28])

    d_cpu = frame.soft_gate(s_cpu)
    d_cuda = frame.soft_gate(s_cpu.cuda()).cpu()
    torch.testing.assert_close(d_cuda, d_cpu, atol=1e-4, rtol=1e-4)

    m_cpu = frame.follow(q_cpu, aim_cpu, etas_cpu, speed=d_cpu)
    m_cuda = frame.follow(q_cpu.cuda(), aim_cpu.cuda(), etas_cpu.cuda(), speed=d_cuda.cuda())
    torch.testing.assert_close(m_cuda.frame.cpu(), m_cpu.frame, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(m_cuda.rotation.cpu(), m_cpu.rotation, atol=5e-4, rtol=5e-4)



