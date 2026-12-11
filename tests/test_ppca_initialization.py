import numpy as np
import pytest

from mgp import CaviMGP, GibbsMGP
from mgp._spectral import ppca_seeds
from mgp._vi import CAVI


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wide_ppca_uses_full_feature_spectrum(dtype):
    # Four orthonormal right singular directions in eight dimensions.
    directions = np.hstack([0.6 * np.eye(4), 0.8 * np.eye(4)])
    X = np.diag([8, 6, 4, 2]) @ directions
    mu, noise, variance, precision, info = ppca_seeds(X, 2, dtype=dtype)

    # Eigenvalues of X.T @ X / n are 16, 9, 4, 1, 0, 0, 0, 0.
    v = 5 / 6
    assert info["numerical_rank"] == 4
    assert info["initial_rank"] == 2
    assert info["ppca_noise_variance"] == pytest.approx(v, rel=2e-6)
    for result in (mu, noise, variance, precision):
        assert result.dtype == dtype
    for result, expected in ((noise, v), (variance, v / 4), (precision, 1 / v)):
        assert result.shape == (8,)
        np.testing.assert_allclose(result, expected, rtol=2e-6)
    assert mu.shape == (8, 2)
    for j, eigenvalue in enumerate([16, 9]):
        np.testing.assert_allclose(
            np.outer(mu[:, j], mu[:, j]),
            (eigenvalue - v) * np.outer(directions[j], directions[j]),
            rtol=2e-6, atol=2e-6,
        )


@pytest.mark.parametrize("K", [3, 5])
def test_overfitted_ppca_reserves_one_direction_and_allows_constant_column(K):
    X = np.diag([8, 4, 2, 0])
    mu, noise, _, _, info = ppca_seeds(X, K, dtype=np.float64)
    assert info["numerical_rank"] == 3
    assert info["initial_rank"] == 2
    np.testing.assert_allclose(noise, 0.5)
    np.testing.assert_allclose(mu @ mu.T, np.diag([15.5, 3.5, 0, 0]))
    np.testing.assert_array_equal(mu[:, 2:], 0)


def test_isotropic_data_can_produce_zero_loading_means():
    mu, noise, _, _, _ = ppca_seeds(2 * np.eye(4), 3, dtype=np.float64)
    np.testing.assert_array_equal(mu, 0)
    np.testing.assert_allclose(noise, 1)


def test_split_eigenvalue_tie_accepts_any_basis_in_the_tied_subspace():
    X = np.diag([8, 4, 4, 2])
    mu, noise, _, _, _ = ppca_seeds(X, 2, dtype=np.float64)
    np.testing.assert_allclose(noise, 2.5)
    np.testing.assert_allclose(mu.T @ mu, np.diag([13.5, 1.5]), atol=1e-13)
    np.testing.assert_allclose(mu[1:, 0], 0, atol=1e-13)
    np.testing.assert_allclose(mu[[0, 3], 1], 0, atol=1e-13)


def test_rank_uses_working_precision():
    X = np.diag([4, 2, 1e-8, 0])
    for dtype, d in [(np.float32, 2), (np.float64, 3)]:
        _, _, _, _, info = ppca_seeds(X, 2, dtype=dtype)
        assert info["numerical_rank"] == d
        assert info["initial_rank"] == d - 1


def test_rank_one_and_zero_fail_explicitly():
    with pytest.raises(ValueError, match="spectral"):
        ppca_seeds(np.diag([4, 0]), 2, dtype=np.float64)
    with pytest.raises(ValueError):
        ppca_seeds(np.zeros((3, 2)), 2, dtype=np.float64)


@pytest.mark.parametrize("dtype, scale", [
    (np.float32, 1e-24), (np.float32, 1e24),
    (np.float64, 1e-200), (np.float64, 1e200),
])
def test_unrepresentable_noise_scales_raise(dtype, scale):
    with pytest.raises(ValueError):
        ppca_seeds(scale * np.diag([4, 2]), 1, dtype=dtype)


def test_cavi_fits_ppca_on_the_prepared_data():
    X = np.array([[2, 3, 1], [4, 8, 1], [3, 5, 2], [6, 7, 4], [3, 4, 5]])
    prepared = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    eigenvalues = np.linalg.eigvalsh(prepared.T @ prepared / len(X))
    model = CaviMGP(
        K=4, init_method="ppca", center=True, standardize=True, max_iter=1,
    ).fit(X)
    assert model.initialization_method_ == "ppca"
    noise = model.initialization_info_["ppca_noise_variance"]
    assert noise == pytest.approx(eigenvalues[0])
    np.testing.assert_array_equal(model.mu_[:, 2:], 0)
    assert model.n_iter_ == 1
    assert np.isfinite(model.elbo_).all()


def test_low_level_cavi_counts_an_uncentered_constant_direction():
    # Uncentered second moments are diag(4, 5); centering would leave rank one.
    X = np.array([[2, -3], [2, -1], [2, 1], [2, 3]])
    fit = CAVI(X, 2, init_method="ppca", center=False, max_iter=1)
    assert fit["initialization_method"] == "ppca"
    info = fit["initialization_info"]
    assert info["numerical_rank"] == 2
    assert info["initial_rank"] == 1
    assert info["ppca_noise_variance"] == pytest.approx(4)
    assert np.isfinite(fit["elbo"][0])


def test_provided_state_bypasses_ppca_rank_requirement():
    state = dict(
        mu=np.ones((2, 1)), V=np.ones((2, 1, 1)), W=np.ones((4, 1)), Phi=np.eye(1),
    )
    X = np.ones((4, 2))
    model = CaviMGP(
        K=1, init_method="ppca", initial_state=state, max_iter=1,
    ).fit(X)
    assert model.initialization_method_ == "provided"
    assert np.isfinite(model.elbo_).all()


def test_ppca_is_opt_in_for_cavi_only():
    assert CaviMGP(K=2).init_method == "spectral_varimax"
    assert GibbsMGP(K=2).init_method == "prior"
    with pytest.raises(ValueError, match="init_method"):
        GibbsMGP(K=2, init_method="ppca", n_iter=2, burn_in=1, thin=1).fit(np.eye(3))
