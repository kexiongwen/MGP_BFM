"""Deterministic FP32 conditional checks, adapted from SRSR_GS (GPL-2.0-only)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgp._gs import _gaussian
from mgp._gs._gaussian import Failure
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


def _check_conditional(sample, args, precision, rhs):
    # Recover the entire affine map, including covariances across rows or observations.
    draws = []
    for z in np.vstack((np.zeros(rhs.size), np.eye(rhs.size))).astype(np.float32):
        draw, info = sample(*args, z.reshape(rhs.shape))
        assert draw.shape == rhs.shape and draw.dtype == np.float32
        assert not info.failure and info.row == -1
        draws.append(np.asarray(draw, np.float64).ravel())
    mean = draws[0]
    transform = (np.stack(draws[1:]) - mean).T
    factor = np.linalg.cholesky(precision)
    np.testing.assert_allclose(mean, np.linalg.solve(precision, rhs.ravel()), atol=3e-6)
    np.testing.assert_allclose(transform @ transform.T, np.linalg.inv(precision), atol=3e-6)
    # Also check the orientation of the supplied innovation.
    np.testing.assert_allclose(factor.T @ transform, np.eye(rhs.size), atol=4e-6)


def test_full_conditionals_in_original_coordinates():
    X, B, eta, D, sigma2 = _ordinary()
    x, b, e, w, s = (a.astype(np.float64) for a in (X, B, eta, D, sigma2))
    inv = np.diag(1. / s)
    scores = np.kron(np.eye(b.shape[1]) + b.T @ inv @ b, np.eye(len(x)))
    _check_conditional(_sample_scores, (X, B, sigma2), scores, b.T @ inv @ x.T)
    loadings = np.diag(w.ravel() ** -2) + np.kron(inv, e @ e.T)
    _check_conditional(_sample_loadings, (X, eta, D, sigma2), loadings, inv @ x.T @ e.T)


def _paired_draws(X, eta, widths, Z=None):
    # Matching score and whitened loading designs, one basis vector per RHS.
    if Z is None:
        Z = np.eye(len(eta), dtype=np.float32)
    B = eta.T * widths
    D = np.broadcast_to(widths, Z.shape)
    scores, si = _sample_scores(X, B, np.ones(len(B), np.float32), Z)
    rows, bi = _sample_loadings(X.T, eta, D, np.ones(len(D), np.float32), Z)
    return (np.asarray(scores, np.float64), si), (np.asarray(rows, np.float64).T, bi)


def test_direct_products_without_spectral_screen_or_qr(monkeypatch):
    X, B, eta, D, sigma2 = _ordinary()
    product = _gaussian.product
    products = []

    def record(a, b):
        products.append((np.asarray(a), np.asarray(b)))
        return product(a, b)

    def unexpected(*args, **kwargs):
        pytest.fail("Direct draws should use neither spectral screening nor QR")

    monkeypatch.setattr(jnp.linalg, "eigvalsh", unexpected)
    monkeypatch.setattr(jnp.linalg, "qr", unexpected)
    monkeypatch.setattr(_gaussian, "product", record)
    with jax.disable_jit():
        _, bi = _sample_loadings(X, eta, D, sigma2, B)
        _, si = _sample_scores(X, B, sigma2, eta)
    assert not bi.failure and not si.failure
    assert len(products) == 4
    np.testing.assert_array_equal(products[0][0], eta)
    np.testing.assert_array_equal(products[0][1], eta.T)
    np.testing.assert_array_equal(products[1][0], X.T / np.sqrt(sigma2)[:, None])
    np.testing.assert_array_equal(products[1][1], eta.T)


def test_collinear_mean_and_variance_in_both_directions():
    # The former spectral screen selected QR for this moderate case.
    n, a = 120, 5.
    eta = np.ones((2, n), np.float32)
    widths = np.full(2, a, np.float32)
    directions = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
    zero = np.zeros((2, 2), np.float32)
    for (draw, info), scale in zip(_paired_draws(eta, eta, widths, zero), [1., a]):
        assert not info.failure
        np.testing.assert_allclose(draw / scale, n*a / (1 + 2*n*a**2), rtol=1e-3)
    for (draw, info), scale in zip(_paired_draws(0 * eta, eta, widths), [1., a]):
        assert not info.failure
        variances = np.sum((directions @ (draw / scale))**2, axis=1)
        np.testing.assert_allclose(variances, [1., 1. / (1 + 2*n*a**2)], rtol=1e-3)


def test_unequal_scales_preserve_variance_in_all_directions():
    eta = np.ones((2, 64), np.float32)
    eta[1, ::2] += 2.**-9
    eta[1, 1::2] -= 2.**-9
    widths = np.array([2.**5, 2.**15], np.float32)
    (scores, si), (rows, bi) = _paired_draws(np.zeros_like(eta), eta, widths)
    assert not (si.failure or bi.failure)
    # Independent double-precision reference in standardized coordinates.
    R = np.linalg.qr(np.vstack((eta.T * widths, np.eye(2))), mode="r")
    for transform in (scores, rows / widths[:, None]):
        whitened = R @ transform
        assert np.linalg.norm(whitened @ whitened.T - np.eye(2), 2) < 1e-3


def test_small_design_entry_times_large_response():
    # A=2^-26 and Y=2^26 contribute one to the first conditional mean.
    X = np.array([[1., 0.]], np.float32)
    B = np.array([[2.**-52, 0., 0.], [0., 2.**-20, 2.**-20]], np.float32)
    s = np.full(2, 2.**-52, np.float32)
    z = np.full((1, 3), .25, np.float32)
    scores, si = _sample_scores(X, B, s, z.T)
    rows, bi = _sample_loadings(X.T, B.T, np.ones_like(z), s[:1], z)
    assert not (si.failure or bi.failure)
    np.testing.assert_allclose([scores[0, 0], rows[0, 0]], 1.25, rtol=2e-6)


@pytest.mark.parametrize("n,a", [(120, 350.), (64, 512.), (1, 2.**26)])
def test_severe_collinearity_invalidates_draw(n, a):
    # At 350 a finite factor can give twice the true directional variance.
    # At 512 adding the unit prior to the Gram diagonal 2**24 rounds away.
    eta = np.ones((2, n), np.float32)
    for draw, info in _paired_draws(0 * eta, eta, np.full(2, a, np.float32)):
        assert info.failure in (Failure.PIVOT, Failure.SAMPLE)
        assert np.isnan(draw).all()


def test_overflowing_precision_rejected_even_when_solve_could_return_zero():
    # One infinite diagonal with a zero RHS may give a finite zero draw.
    eta = np.diag(np.array([2.**22, 1.], np.float32))
    widths = np.array([2.**48, 1.], np.float32)
    for draw, info in _paired_draws(np.zeros_like(eta), eta, widths):
        assert info.failure == Failure.SCALE and np.isnan(draw).all()


def test_zero_scale_disables_unused_overflowing_score():
    E = np.diag(np.array([2.**85, 1.], np.float32))
    D = np.array([[0., 1.], [0., 0.]], np.float32)
    draw, info = _sample_loadings(np.zeros_like(E), E, D, np.ones(2, np.float32),
                                  np.ones_like(D))
    assert not info.failure
    np.testing.assert_array_equal(draw[D == 0], 0.)
    np.testing.assert_allclose(draw[0, 1], 1 / np.sqrt(2.), rtol=2e-6)


def test_underflowing_gram_cannot_silently_drop_the_likelihood():
    # eta**2 vanishes in FP32, but eta*D/sigma and X/sigma are both one.
    X = np.array([[2.**-30]], np.float32)
    eta = np.array([[2.**-78]], np.float32)
    D = np.array([[2.**48]], np.float32)
    for z in [0., 1.]:
        draw, info = _sample_loadings(X, eta, D, np.array([2.**-60], np.float32),
                                      np.full_like(D, z))
        assert info.failure == Failure.SCALE and np.isnan(draw).all()


def test_tiny_whitened_mean_failure_is_independent_of_innovation():
    X = np.array([[2.**-72]], np.float32)
    eta = np.array([[2.**14]], np.float32)
    D = np.array([[2.**46]], np.float32)
    for z in [0., 1.]:
        draw, info = _sample_loadings(X, eta, D, np.ones(1, np.float32), np.full_like(D, z))
        assert info.failure == Failure.SCALE and np.isnan(draw).all()


@pytest.mark.parametrize("where", ["response", "precision", "rhs", "draw"])
def test_first_bad_loading_row_invalidates_whole_batch(where):
    X = np.zeros((1, 65), np.float32)
    E = np.ones((1, 1), np.float32)
    D = np.ones((65, 1), np.float32)
    s = np.ones(65, np.float32)
    z = np.zeros_like(D)
    if where == "response":
        X[0, -1], s[-1] = 2.**110, 0.
    elif where == "precision":
        D[-1] = 2.**70
    elif where == "rhs":
        X[0, -1], D[-1] = 2.**100, 2.**40
    else:
        E[:] = 0.
        D[-1], z[-1] = 2.**100, 2.**40
    draw, info = _sample_loadings(X, E, D, s, z)
    assert info.row == 64 and np.isnan(draw).all()
    assert info.failure == (Failure.SAMPLE if where == "draw" else Failure.SCALE)


def test_invalid_inputs_and_innovations_are_rejected():
    X, B, eta, D, sigma2 = _ordinary()
    bad_s = sigma2.copy()
    bad_s[2] = np.inf
    bad_D = D.copy()
    bad_D[2, 0] = -1.
    for draw, info in [_sample_scores(X, B, bad_s, eta),
                       _sample_loadings(X, eta, D, bad_s, B),
                       _sample_loadings(X, eta, bad_D, sigma2, B)]:
        assert info.failure == Failure.INPUT and np.isnan(draw).all()
    for draw, info in [_sample_scores(X, B, sigma2, np.full_like(eta, np.nan)),
                       _sample_loadings(X, eta, D, sigma2, np.full_like(B, np.inf))]:
        assert info.failure == Failure.INNOVATION and np.isnan(draw).all()
