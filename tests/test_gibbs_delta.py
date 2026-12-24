import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgp import set_precision
from mgp._gs import delta_sample


def _reference(B, phi, log_delta, innovations):
    """Rebuild each full conditional from the latest increments in float64."""
    tiny = np.finfo(B.dtype).tiny
    state = log_delta.astype(np.float64)
    with np.errstate(divide="ignore"):
        terms = np.log(phi.astype(np.float64)) + 2 * np.log(np.abs(B.astype(np.float64)))
    for h, g in enumerate(innovations):
        # Exclude h from each product and sum over all rows and columns >= h.
        others = state.copy()
        others[h] = 0
        weighted = terms[:, h:] + np.cumsum(others)[h:]
        log_sum = np.logaddexp.reduce(weighted.ravel())
        log_rate = np.logaddexp(0, log_sum - np.log(2))
        state[h] = np.log(max(tiny, float(g) / np.exp(min(log_rate, 80))))
    return state


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("B, log_delta, innovations", [
    pytest.param([[1.5], [-0.5]], [2], [4], id="single"),
    pytest.param([[1, 0, -2, 0.1], [-1, 0, 0.7, 3]],
                 [2, -1, 1.5, -0.7], [7, 4, 2, 3], id="latest-prefix"),
    # The old suffix offsets the float32 underflow of the squared loading.
    pytest.param([[1, 0, 1e-26, 0], [0, 0, -2e-26, 0]],
                 [1, 60, 60, 175], [8, 3, 5, 2], id="tiny-and-dead-columns"),
    pytest.param([[1e24, 1e24]], [0, 0], [2, 1e-35], id="rate-cap-and-floor"),
])
def test_batched_delta_matches_sequential_conditionals(
    monkeypatch, dtype, B, log_delta, innovations,
):
    B = np.asarray(B, dtype=dtype)
    p, K = B.shape
    phi = np.linspace(0.5, 2, p * K, dtype=dtype).reshape(p, K)
    log_delta = np.asarray(log_delta, dtype=dtype)
    innovations = np.asarray(innovations, dtype=dtype)
    a1, a2 = 1.75, 3.25
    shapes = []

    def fixed_gamma(key, a, shape=None, dtype=None):
        assert shape is None or shape == (K,)
        assert np.dtype(dtype) == innovations.dtype
        shapes.append(np.asarray(a))
        return jnp.asarray(innovations)

    monkeypatch.setattr(jax.random, "gamma", fixed_gamma)
    previous = set_precision(np.dtype(dtype).name)
    try:
        actual = delta_sample(jax.random.PRNGKey(42), B, phi, log_delta, a1, a2)
    finally:
        set_precision(previous)

    assert len(shapes) == 1
    expected_shapes = np.where(np.arange(K) == 0, a1, a2) + p * np.arange(K, 0, -1) / 2
    np.testing.assert_array_equal(shapes[0], expected_shapes)
    assert actual.dtype == B.dtype
    expected = _reference(B, phi, log_delta, innovations)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5 if dtype == np.float32 else 1e-12)
