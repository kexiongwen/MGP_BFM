"""Exercise the compiled sampler and the on-demand score draws with real keys."""

import numpy as np
import pytest

from mgp import GibbsMGP, get_precision


@pytest.mark.parametrize("precision, init_method", [
    ("float32", "prior"),
    ("float64", "spectral_varimax"),
    ("float32", "ppca"),
    ("float64", "ppca"),
])
def test_gibbs_reproducibility(precision, init_method):
    X = np.random.default_rng(11).normal(size=(7, 5))
    original_precision = get_precision()
    kwargs = dict(
        K=3, precision=precision, init_method=init_method, seed=2026, verbose=False,
        n_iter=9, burn_in=2, thin=2,
    )
    # Three retained draws and a final unretained sweep.
    first = GibbsMGP(**kwargs).fit(X)
    second = GibbsMGP(**kwargs).fit(X)
    assert first.precision_used_ == precision
    assert first.initialization_method_ == init_method
    for name, shape in [
        ("B_samples_", (3, 5, 3)),
        ("sigma2_samples_", (3, 5)),
        ("eta_last_", (3, 7)),
        ("D_last_", (5, 3)),
    ]:
        actual = getattr(first, name)
        assert actual.shape == shape and actual.dtype == np.dtype(precision)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, getattr(second, name))
    assert (first.sigma2_samples_ > 0).all()
    assert not np.array_equal(first.B_samples_[0], first.B_samples_[1])

    scores = first.sample_factors(X, seed=123, batch_size=2)["eta_sample"]
    assert scores.shape == (3, 3, 7) and scores.dtype == np.dtype(precision)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(
        scores, second.sample_factors(X, seed=123, batch_size=2)["eta_sample"]
    )
    assert get_precision() == original_precision
