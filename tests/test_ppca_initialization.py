import jax
import numpy as np
import pytest

from mgp import CaviMGP, GibbsMGP, set_precision
from mgp._gs import GS_MGP
from mgp._gs.GS_MGP import _ppca_initial_state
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


def test_ppca_is_opt_in():
    assert CaviMGP(K=2).init_method == "spectral_varimax"
    assert GibbsMGP(K=2).init_method == "prior"
    with pytest.raises(ValueError, match="init_method"):
        GibbsMGP(K=2, init_method="spectral", n_iter=2, burn_in=1, thin=1).fit(np.eye(3))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gibbs_ppca_initial_shrinkage_and_first_sweep(dtype):
    # Rank three, two retained directions, three zero loading columns.
    # n != p distinguishes the two denominators in the moment match.
    X = np.pad(np.diag([8., 4., 2., 0.]), ((0, 0), (0, 2))).astype(dtype)
    n, p = X.shape
    K, nu, seed = 5, 5.0, 17
    v = 1 / (p - 2)
    energies = np.array([16 - v, 4 - v, 0, 0, 0])
    tau = 1 / (energies / p + v / n)
    delta = tau / np.r_[1., tau[:-1]]
    phi_key, chain_key = jax.random.split(jax.random.PRNGKey(seed))
    previous = set_precision(np.dtype(dtype).name)
    try:
        state, info = _ppca_initial_state(phi_key, X, K, nu)
        fit = GS_MGP(X, K, nu=nu, n_iter=1, burn_in=0, thin=1,
                     init_method="ppca", seed=seed, verbose=False)
    finally:
        set_precision(previous)

    assert fit["initialization_method"] == "ppca"
    assert fit["initialization_info"] == info
    assert info["initial_rank"] == 2 and info["tail_columns"] == 3
    assert info["ppca_noise_variance"] == pytest.approx(v)
    assert all(a.dtype == dtype for a in state)
    B, sigma2, phi, log_delta = (np.asarray(a, dtype=np.float64) for a in state)
    tol = 5e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(sigma2, v, rtol=tol)
    np.testing.assert_allclose(B.T @ B, np.diag(energies), atol=tol)
    np.testing.assert_allclose(np.exp(log_delta), delta, rtol=tol)
    np.testing.assert_array_equal(log_delta[3:], 0)
    unit_gamma = jax.random.gamma(phi_key, (nu + 1) / 2, shape=B.shape, dtype=dtype)
    expected_phi = 2 * np.asarray(unit_gamma) / (nu + B**2 * tau)
    np.testing.assert_allclose(phi, expected_phi, rtol=tol)

    # Reconstruct the first score and loading draws in original coordinates.
    # There must be no extra eta or delta update before this sweep.
    first_key = jax.random.split(chain_key, 2)[0]
    eta_key, _, _, B_key = jax.random.split(first_key, 4)
    z_eta = np.asarray(jax.random.normal(eta_key, (K, n), dtype=dtype))
    P = np.eye(K) + B.T @ B / v
    eta = (np.linalg.solve(P, B.T @ X.T / v)
           + np.linalg.solve(np.linalg.cholesky(P).T, z_eta))
    z_B = np.asarray(jax.random.normal(B_key, (p, K), dtype=dtype))
    expected_B = np.empty_like(B)
    for j in range(p):
        P = eta @ eta.T / v + np.diag(expected_phi[j] * tau)
        expected_B[j] = (np.linalg.solve(P, eta @ X[:, j] / v)
                         + np.linalg.solve(np.linalg.cholesky(P).T, z_B[j]))
    np.testing.assert_allclose(fit["B"][0], expected_B, atol=tol, rtol=tol)
    assert np.any(fit["B"][0, :, 2:] != 0)


def test_gibbs_ppca_preprocessing_and_rank_check():
    X = np.random.default_rng(45).normal(size=(7, 5)) + np.arange(5)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    spectrum = np.linalg.eigvalsh(Z.T @ Z / len(X))
    opts = dict(K=3, init_method="ppca", precision="float64", center=True,
                standardize=True, n_iter=9, burn_in=2, thin=2, seed=7, verbose=False)
    model = GibbsMGP(**opts).fit(X)
    assert model.initialization_info_["ppca_noise_variance"] == pytest.approx(
        spectrum[:2].mean()
    )
    other = GibbsMGP(**opts, init_seed=91).fit(X)
    np.testing.assert_array_equal(model.B_samples_, other.B_samples_)
    with pytest.raises(ValueError, match="numerical rank >= 2"):
        model.fit(np.ones_like(X))
