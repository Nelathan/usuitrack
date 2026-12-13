import pytest
import torch

from usuitrack import frame, polar


def _iterated(matrix: torch.Tensor, schedule) -> torch.Tensor:
    """SPEC step 4's iteration on X itself, in float64: X <- (a I + b H + c H^2) X, H = X X^T."""
    x = matrix.double()
    transposed = x.shape[-2] > x.shape[-1]
    x = x.mT if transposed else x
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    for a, b, c in schedule:
        h = x @ x.mT
        eye = torch.eye(h.shape[-1], dtype=h.dtype)
        x = (a * eye + b * h + c * h @ h) @ x
    return (x.mT if transposed else x).float()


@pytest.mark.parametrize("shape", [(96, 20), (20, 96), (3, 300, 40), (64, 64)])
@pytest.mark.parametrize("schedule", [polar.NEWTON_SCHULZ_COEFFICIENTS, frame.FOLLOW_SCHEDULE])
def test_the_gram_route_is_the_iteration_on_the_matrix(shape, schedule):
    """Every iterate is X C with C a polynomial in X^T X, so running the schedule on the
    Gram lands where the iteration on X does."""
    matrix = torch.randn(*shape) @ torch.diag(torch.logspace(0, -2, shape[-1]))
    torch.testing.assert_close(polar.newton_schulz(matrix, schedule), _iterated(matrix, schedule), rtol=1e-4, atol=1e-5)


def test_a_zero_matrix_maps_to_zero():
    assert polar.newton_schulz(torch.zeros(3, 50, 8)).abs().max() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel runs on CUDA")
@pytest.mark.parametrize("rank", [1, 20, 32, 64, 77, 96, 128, 192, 256, 480])
@pytest.mark.parametrize("schedule", [polar.NEWTON_SCHULZ_COEFFICIENTS, frame.FOLLOW_SCHEDULE])
def test_the_cuda_kernel_lands_where_the_eager_loop_lands(rank, schedule):
    """Against the eager loop on CPU in fp32, across both the in-register (`r <= 64`) and
    multi-CTA (`r > 64`) regimes, for frame-like and ill-conditioned moment-like Grams."""
    torch.manual_seed(0)
    batch = 2 if rank >= 256 else 4
    q = torch.linalg.qr(torch.randn(batch, 2 * rank + 8, rank))[0]
    for x in (q + 3.0 * torch.randn_like(q) / q.shape[-2] ** 0.5, torch.randn_like(q) @ torch.diag(torch.logspace(0, -2, rank))):
        gram = x.mT @ x
        expected = polar.gram_polynomial(gram, schedule)
        torch.testing.assert_close(polar.gram_polynomial(gram.cuda(), schedule).cpu(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel runs on CUDA")
@pytest.mark.parametrize("rank", [16, 64, 96, 192, 480])
def test_cuda_retract_gram_and_extreme_scales_match_eager(rank):
    """Unnormalized 2-step retraction (`normalize=False`) and extreme input scales (`1e-10`, `1e10`)
    stay within fp32 rounding of eager CPU across both kernel regimes without overflow."""
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(2, 2 * rank, rank))[0]
    t = 0.955 * q + 0.295 * torch.randn_like(q) / (2 * rank) ** 0.5
    gt = t.mT @ t
    expected_retract = polar.gram_polynomial(gt, frame.RETRACTION_SCHEDULE, normalize=False)
    actual_retract = polar.gram_polynomial(gt.cuda(), frame.RETRACTION_SCHEDULE, normalize=False).cpu()
    torch.testing.assert_close(actual_retract, expected_retract, rtol=1e-4, atol=1e-5)

    for scale in (1e-10, 1e10):
        x = (scale * (q + 0.5 * torch.randn_like(q) / (2 * rank) ** 0.5)).cuda()
        with polar.ieee_fp32():
            g = x.mT @ x
        out = polar.gram_polynomial(g, polar.NEWTON_SCHULZ_COEFFICIENTS)
        assert torch.isfinite(out).all()
        ref = polar.gram_polynomial(g.cpu(), polar.NEWTON_SCHULZ_COEFFICIENTS)
        torch.testing.assert_close((x.cpu() @ out.cpu()), (x.cpu() @ ref), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TF32 matmul runs on CUDA")
def test_newton_schulz_matches_ieee_fp32_even_when_tf32_is_enabled():
    """With global TF32 enabled, `newton_schulz` must still run its Gram and closing
    product in IEEE fp32: 10-bit TF32 Gram rounding drives small eigenvalues negative
    on ill-conditioned matrices and gets amplified super-exponentially by the quintic
    schedule."""
    torch.manual_seed(0)
    u1 = torch.randn(4, 5120, 1, device="cuda")
    w = torch.randn(4, 1, 96, device="cuda")
    x = u1 @ w + 3e-4 * torch.randn(4, 5120, 96, device="cuda")
    x = x / x.norm(dim=(-2, -1), keepdim=True)
    prev = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        expected = polar.newton_schulz(x, frame.FOLLOW_SCHEDULE)
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        actual = polar.newton_schulz(x, frame.FOLLOW_SCHEDULE)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert torch.linalg.svdvals(actual).max().item() < 1.05
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    finally:
        torch.backends.cuda.matmul.fp32_precision = prev
