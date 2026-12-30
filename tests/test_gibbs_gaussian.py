import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mgp
from mgp._gs import B_sample, eta_sample


X = np.array([[1.0, -0.5, 0.3, 1.2], [0.2, 1.5, -1.0, 0.7], [-0.4, 0.9, 0.8, -0.2]])
SIGMA2 = np.array([0.4, 1.2, 0.7, 2.0])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    previous = mgp.set_precision(np.dtype(request.param).name)
    try:
        yield request.param
    finally:
        mgp.set_precision(previous)


def _check_gaussian(monkeypatch, dtype, sampler, args, mean, covariance):
    # For an affine draw m + A z, zero gives m and the basis gives all
    # columns of A. Check cross-row and cross-sample covariances as well.
    innovations = np.vstack([np.zeros(mean.size), np.eye(mean.size)])
    vectors = iter(innovations)
    expected_dtype = np.dtype(dtype)

    def normal(key, shape, dtype):
        assert tuple(shape) == mean.shape and np.dtype(dtype) == expected_dtype
        return jnp.asarray(next(vectors).reshape(shape), dtype=dtype)

    monkeypatch.setattr(jax.random, "normal", normal)
    key = jax.random.PRNGKey(0)
    draws = []
    for _ in range(len(innovations)):
        draw = np.asarray(sampler(key, *args))
        assert draw.shape == mean.shape and draw.dtype == dtype
        draws.append(draw.astype(np.float64).ravel())
    assert next(vectors, None) is None

    origin = draws[0]
    A = (np.stack(draws[1:]) - origin).T
    tol = 2e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(origin, mean.ravel(), atol=tol, rtol=tol)
    np.testing.assert_allclose(A @ A.T, covariance, atol=tol, rtol=tol)


def test_score_conditional(monkeypatch, dtype):
    B = np.array([[0.5, 1.3], [-0.6, 0.4], [0.8, 0.3], [0.2, -0.4]])
    precision = np.eye(B.shape[1]) + B.T @ np.diag(1 / SIGMA2) @ B
    mean = np.linalg.solve(precision, B.T @ np.diag(1 / SIGMA2) @ X.T)
    # Row-major flattening of (K, n) puts sample indices inside each factor.
    covariance = np.kron(np.linalg.inv(precision), np.eye(len(X)))
    _check_gaussian(monkeypatch, dtype, eta_sample, (X, B, SIGMA2), mean, covariance)


def test_loading_conditional(monkeypatch, dtype):
    eta = np.array([[1.0, 0.2, -0.7], [0.5, -0.3, -1.2]])
    D = np.array([[0.3, 1.7], [0.5, 0.9], [2.0, 0.6], [0.1, 0.4]])
    mean = np.empty_like(D)
    covariance = np.zeros((D.size, D.size))
    K = eta.shape[0]
    for j, s2 in enumerate(SIGMA2):
        # Reference in the original loading coordinates, without whitening.
        precision = np.diag(1 / D[j] ** 2) + eta @ eta.T / s2
        mean[j] = np.linalg.solve(precision, eta @ X[:, j] / s2)
        block = slice(j * K, (j + 1) * K)
        covariance[block, block] = np.linalg.inv(precision)
    _check_gaussian(monkeypatch, dtype, B_sample, (X, D, eta, SIGMA2), mean, covariance)


def test_zero_and_tiny_loading_scales(monkeypatch, dtype):
    # An unwhitened prior precision would overflow for the tiny scale.
    tiny_scale = np.finfo(dtype).tiny ** 0.75
    D = np.array([[0.0, tiny_scale], [0.5, 0.0]], dtype=dtype)
    eta = np.array([[1.0, 0.2], [0.5, -0.3]])
    monkeypatch.setattr(jax.random, "normal", lambda key, shape, dtype: jnp.ones(shape, dtype))
    draw = np.asarray(B_sample(jax.random.PRNGKey(1), X[:2, :2], D, eta, SIGMA2[:2]))
    assert np.isfinite(draw).all()
    np.testing.assert_array_equal(draw[D == 0], 0)
    assert draw[0, 1] == D[0, 1]


@pytest.mark.parametrize("dtype", [np.float32], indirect=True)
@pytest.mark.parametrize("amplitude", [0., 4096.], ids=["prior", "qr"])
def test_public_draws_use_unsplit_keys(dtype, amplitude):
    # The two designs have one nonzero row [a, a]. At a=4096, adding
    # the unit prior to a**2 rounds away in FP32, forcing augmented QR.
    data = np.zeros_like(X, dtype=dtype)
    B = np.zeros((data.shape[1], 2), dtype=dtype)
    eta = np.zeros((2, data.shape[0]), dtype=dtype)
    B[0] = eta[:, 0] = amplitude
    D = np.ones_like(B)
    D[1] = [0., np.finfo(dtype).tiny ** 0.75]
    D[2] = 0.
    sigma2 = np.ones(len(B), dtype=dtype)

    ke, kb = jax.random.split(jax.random.PRNGKey(37))
    ze = np.asarray(jax.random.normal(ke, eta.shape, dtype=dtype))
    zb = np.asarray(jax.random.normal(kb, B.shape, dtype=dtype))
    # Independent FP64 reference with the positive-diagonal noise factor.
    R = np.linalg.cholesky(np.eye(2) + amplitude**2).T
    expected_eta = np.linalg.solve(R, ze)
    expected_B = np.linalg.solve(R, zb.T).T
    # These rows are effectively prior-only even in the mixed QR batch.
    expected_B[1:3] = D[1:3] * zb[1:3]
    scores = eta_sample(ke, data, B, sigma2)
    loadings = B_sample(kb, data, D, eta, sigma2)
    np.testing.assert_allclose(scores, expected_eta, rtol=3e-6, atol=0)
    np.testing.assert_allclose(loadings, expected_B, rtol=3e-6, atol=0)


def test_positive_residual_variances_below_floor(dtype):
    # At the variance floor, the standardized design is 1 and response
    # is 2 for both conditionals, giving mean 1 and variance 1/2.
    floor = np.sqrt(np.finfo(dtype).tiny)
    sigma2 = np.array([floor / 16], dtype=dtype)
    design = np.array([[np.sqrt(floor)]], dtype=dtype)
    key = jax.random.PRNGKey(71)
    z = np.asarray(jax.random.normal(key, design.shape, dtype=dtype))
    expected = 1 + z / np.sqrt(2.)
    scores = eta_sample(key, 2 * design, design, sigma2)
    loadings = B_sample(key, 2 * design, np.ones_like(design), design, sigma2)
    np.testing.assert_allclose(scores, expected, rtol=2e-6)
    np.testing.assert_allclose(loadings, expected, rtol=2e-6)


@pytest.mark.parametrize("dtype", [np.float32], indirect=True)
def test_qr_uses_same_floor_for_design_and_response(dtype):
    sd = np.finfo(dtype).tiny ** .25
    data = np.array([[sd]], dtype)
    design = np.full((1, 2), 64. * sd, dtype)
    w = np.ones_like(design)
    key = jax.random.PRNGKey(18)
    floor = np.array([sd * sd], dtype)
    for small in [floor / 16, np.zeros_like(floor)]:
        np.testing.assert_array_equal(eta_sample(key, data, design, small),
                                      eta_sample(key, data, design, floor))
        np.testing.assert_array_equal(B_sample(key, data, w, design.T, small),
                                      B_sample(key, data, w, design.T, floor))
