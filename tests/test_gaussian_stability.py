"""Deterministic FP32 conditional checks, adapted from SRSR_GS (GPL-2.0-only)."""

import numpy as np
import pytest

from mgp._gs._gaussian import Failure, Risk, THRESHOLD
from mgp._gs.B_sample import _sample_loadings
from mgp._gs.eta_sample import _sample_scores


def _ordinary():
    # More factors than observations, including one unobserved direction.
    X = np.array([[1., -2., .5, 0.], [-.5, 1., 3., 0.]], np.float32)
    B = np.array([[1., .6, 0.], [.5, -.2, 0.], [1.2, .9, 0.], [0., 0., 0.]], np.float32)
    eta = np.array([[1., -.4], [.5, 1.3], [0., 0.]], np.float32)
    D = np.array([[.5, 1.2, .8], [1.8, .4, .7], [.8, 1.4, 1.], [.1, .2, .3]], np.float32)
    sigma2 = np.array([.5, 2., 1.25, 1.], np.float32)
    return X, B, eta, D, sigma2


def _check_conditional(sample, args, precision, rhs, threshold):
    # Recover the entire affine map, including covariances across rows or observations.
    draws = []
    for z in np.vstack((np.zeros(rhs.size), np.eye(rhs.size))).astype(np.float32):
        draw, info = sample(*args, z.reshape(rhs.shape), threshold)
        assert draw.shape == rhs.shape and draw.dtype == np.float32
        assert not info.failure and bool(info.risk) == (threshold == 2.)
        draws.append(np.asarray(draw, np.float64).ravel())
    mean = draws[0]
    transform = (np.stack(draws[1:]) - mean).T
    factor = np.linalg.cholesky(precision)
    np.testing.assert_allclose(mean, np.linalg.solve(precision, rhs.ravel()), atol=3e-6)
    np.testing.assert_allclose(transform @ transform.T, np.linalg.inv(precision), atol=3e-6)
    # A sign flip in QR would preserve covariance but change the innovation.
    np.testing.assert_allclose(factor.T @ transform, np.eye(rhs.size), atol=4e-6)


@pytest.mark.parametrize("threshold", [THRESHOLD, 2.], ids=["cholesky", "forced_qr"])
def test_full_conditionals_in_original_coordinates(threshold):
    X, B, eta, D, sigma2 = _ordinary()
    x, b, e, w, s = (a.astype(np.float64) for a in (X, B, eta, D, sigma2))
    inv = np.diag(1. / s)
    scores = np.kron(np.eye(b.shape[1]) + b.T @ inv @ b, np.eye(len(x)))
    _check_conditional(_sample_scores, (X, B, sigma2), scores, b.T @ inv @ x.T, threshold)
    loadings = np.diag(w.ravel() ** -2) + np.kron(inv, e @ e.T)
    _check_conditional(_sample_loadings, (X, eta, D, sigma2), loadings, inv @ x.T @ e.T,
                       threshold)


def _paired_draws(X, eta, widths, threshold=THRESHOLD):
    # Matching score and whitened loading designs, one basis vector per RHS.
    Z = np.eye(len(eta), dtype=np.float32)
    B = eta.T * widths
    D = np.broadcast_to(widths, Z.shape)
    scores, si = _sample_scores(X, B, np.ones(len(B), np.float32), Z, threshold)
    rows, bi = _sample_loadings(X.T, eta, D, np.ones(len(D), np.float32), Z, threshold)
    return (np.asarray(scores, np.float64), si), (np.asarray(rows, np.float64).T, bi)


@pytest.mark.parametrize("unequal", [False, True])
def test_collinearity_preserves_variance_in_all_directions(unequal):
    # With identical columns, adding 1 to the Gram diagonal 2**24 rounds away.
    eta = np.ones((2, 64), np.float32)
    widths = np.full(2, 512., np.float32)
    if unequal:
        widths[:] = [2.**5, 2.**15]
        eta[1, ::2] += 2.**-9
        eta[1, 1::2] -= 2.**-9
    (scores, si), (rows, bi) = _paired_draws(np.zeros_like(eta), eta, widths)
    assert si.risk == bi.risk == Risk.SPECTRUM and not (si.failure or bi.failure)
    R = np.linalg.qr(np.vstack((eta.T * widths, np.eye(2))), mode="r")
    for transform in (scores, rows / widths[:, None]):
        whitened = R @ transform
        assert np.linalg.norm(whitened @ whitened.T - np.eye(2), 2) < 1e-3


def test_collinear_nonzero_conditional_mean():
    # For 120 identical rows [a,a] the mean along either coordinate is
    # n*a / (1 + 2*n*a**2). At a=350 the old solve could be finite but wrong.
    n, a = 120, 350.
    X = np.ones((2, n), np.float32)
    z = np.zeros((2, 2), np.float32)
    scores, si = _sample_scores(X, a * X.T, X[0], z, THRESHOLD)
    rows, bi = _sample_loadings(X.T, X, np.full_like(z, a), X[:, 0], z, THRESHOLD)
    assert si.risk == bi.risk == Risk.SPECTRUM and not (si.failure or bi.failure)
    expected = n * a / (1. + 2 * n * a**2)
    np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=0)
    np.testing.assert_allclose(rows, a * expected, rtol=1e-4, atol=0)


def test_threshold_uses_unit_diagonal_coordinates():
    # The relative minimum eigenvalue is 1/(1 + 64*25), the absolute one is 1.
    eta = np.ones((2, 64), np.float32)
    for threshold, risk in [(1e-4, 0), (THRESHOLD, Risk.SPECTRUM)]:
        for _, info in _paired_draws(np.zeros_like(eta), eta, np.full(2, 5., np.float32),
                                     threshold):
            assert info.risk == risk and not info.failure


def test_whole_batch_qr_when_only_tail_row_is_risky():
    rng = np.random.default_rng(178)
    X = rng.standard_normal((64, 65)).astype(np.float32)
    eta = np.ones((2, 64), np.float32)
    D = rng.uniform(.01, .08, (65, 2)).astype(np.float32)
    args = (X, eta, D, np.ones(65, np.float32), rng.standard_normal(D.shape).astype(np.float32))
    ordinary, info = _sample_loadings(*args, THRESHOLD)
    assert not info.risk and not info.failure
    D[-1] = 350.
    auto, info = _sample_loadings(*args, THRESHOLD)
    forced, _ = _sample_loadings(*args, 2.)
    assert info.risk == Risk.SPECTRUM and info.row == 64 and not info.failure
    assert np.isfinite(auto).all()
    np.testing.assert_array_equal(auto, forced)
    np.testing.assert_allclose(auto[:-1], ordinary[:-1], rtol=5e-6, atol=2e-6)


def test_overflowing_gram_recovers_finite_means_and_noise():
    X = np.array([[2., 1.], [1., -2.]], np.float32)
    eta = np.diag(np.array([2.**22, 1.], np.float32))
    widths = np.array([2.**48, 1.], np.float32)
    (scores, si), (rows, bi) = _paired_draws(X, eta, widths)
    assert si.risk == bi.risk == Risk.GRAM and not (si.failure or bi.failure)
    a = (np.diag(eta).astype(np.float64) * widths)[:, None]
    expected = a * X.T / (1. + a**2) + np.eye(2) / np.hypot(1., a)
    np.testing.assert_allclose(scores, expected, rtol=3e-6, atol=0)
    np.testing.assert_allclose(rows, widths[:, None] * expected, rtol=3e-6, atol=0)


def test_underflowing_gram_keeps_likelihood():
    # eta**2 vanishes in FP32, but both eta*D/sigma and X/sigma are one.
    X = np.array([[2.**-30]], np.float32)
    eta = np.array([[2.**-78]], np.float32)
    D = np.array([[2.**48]], np.float32)
    for z in [0., 1.]:
        draw, info = _sample_loadings(X, eta, D, np.array([2.**-60], np.float32),
                                      np.full_like(D, z), THRESHOLD)
        assert not info.failure
        np.testing.assert_allclose(draw, 2.**48 * (.5 + z / np.sqrt(2.)), rtol=2e-6, atol=0)


def test_qr_preserves_small_design_entry_times_large_response():
    # The last two columns trigger QR. The first has A=2^-26 and Y=2^26,
    # so its contribution to the conditional mean must not disappear in Q.
    X = np.array([[1., 0.]], np.float32)
    B = np.array([[2.**-52, 0., 0.], [0., 2.**-20, 2.**-20]], np.float32)
    s = np.full(2, 2.**-52, np.float32)
    z = np.full((1, 3), .25, np.float32)
    scores, si = _sample_scores(X, B, s, z.T, THRESHOLD)
    rows, bi = _sample_loadings(X.T, B.T, np.ones_like(z), s[:1], z, THRESHOLD)
    assert si.risk == bi.risk == Risk.SPECTRUM and not (si.failure or bi.failure)
    np.testing.assert_allclose([scores[0, 0], rows[0, 0]], 1.25, rtol=2e-6)


def test_exponent_rescaling_handles_both_extremes_in_one_row():
    # D * norm(eta) overflows and underflows, but both posterior SDs fit.
    eta = np.diag(np.array([2.**85, 2.**-70], np.float32))
    D = np.array([[2.**48, 2.**-90], [0., 1.]], np.float32)
    sigma2 = np.full(2, 2.**32, np.float32)
    X = np.zeros((2, 2), np.float32)
    draw, info = _sample_loadings(X, eta, D, sigma2, np.ones_like(D), THRESHOLD)
    expected = D / np.hypot(1., D.astype(np.float64) * np.diag(eta) / 2.**16)
    assert info.risk == Risk.GRAM and not info.failure
    np.testing.assert_allclose(draw, expected, rtol=2e-6, atol=0)


def test_qr_preserves_tiny_whitened_mean_before_undoing_prior_scaling():
    # Back substitution can flush 2**-132 to zero before multiplying by D.
    X = np.array([[2.**-72]], np.float32)
    eta = np.array([[2.**14]], np.float32)
    D = np.array([[2.**46]], np.float32)
    for z in [0., 1.]:
        draw, info = _sample_loadings(X, eta, D, np.ones(1, np.float32),
                                      np.full_like(D, z), THRESHOLD)
        assert info.risk == Risk.SOLVE and not info.failure
        np.testing.assert_allclose(draw, 2.**-86 + z * 2.**-14, rtol=2e-6, atol=0)


def test_unresolved_augmented_rank_fails_closed():
    eta = np.array([[1., 0.], [1., 0.]], np.float32)
    for draw, info in _paired_draws(np.zeros_like(eta), eta, np.full(2, 2.**26, np.float32)):
        assert info.failure == Failure.QR_FACTOR and np.isnan(draw).all()


def test_invalid_inputs_and_innovations_are_rejected():
    X, B, eta, D, sigma2 = _ordinary()
    bad_s = sigma2.copy()
    bad_s[2] = np.inf
    bad_D = D.copy()
    bad_D[2, 0] = -1.
    for draw, info in [_sample_scores(X, B, bad_s, eta, THRESHOLD),
                       _sample_loadings(X, eta, D, bad_s, B, THRESHOLD),
                       _sample_loadings(X, eta, bad_D, sigma2, B, THRESHOLD)]:
        assert info.failure == Failure.INPUT and np.isnan(draw).all()
    for draw, info in [_sample_scores(X, B, sigma2, np.full_like(eta, np.nan), THRESHOLD),
                       _sample_loadings(X, eta, D, sigma2, np.full_like(B, np.inf), THRESHOLD)]:
        assert info.failure == Failure.INNOVATION and np.isnan(draw).all()
