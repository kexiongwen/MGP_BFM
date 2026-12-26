"""Independent checks of the standard-normal start and Gibbs timing boundaries."""

from importlib import import_module
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from mgp import GibbsMGP, get_precision, set_precision
from mgp._gs import GS_MGP
from mgp._gs.GS_MGP import _standard_normal_initial_state


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_standard_normal_state_and_first_sweep(dtype):
    X = np.random.default_rng(91).normal(size=(7, 5)).astype(dtype)
    n, p = X.shape
    K, nu, seed, init_seed = 3, 5.0, 17, 265146708
    phi_key, chain_key = jax.random.split(jax.random.PRNGKey(seed))
    previous = set_precision(np.dtype(dtype).name)
    try:
        state, info = _standard_normal_initial_state(phi_key, X, K, nu, init_seed)
        fit = GS_MGP(X, K, nu=nu, seed=seed, init_seed=init_seed,
                     init_method="standard_normal", n_iter=1, burn_in=0, thin=1,
                     verbose=False)
    finally:
        set_precision(previous)

    assert info == fit["initialization_info"]
    assert info["init_seed"] == init_seed
    assert all(x.dtype == dtype for x in state)
    B, sigma2, phi, log_delta = map(np.asarray, state)
    # The reference simulation scripts round NumPy's float64 draws after sampling.
    expected_B0 = np.random.default_rng(init_seed).standard_normal((p, K)).astype(dtype)
    np.testing.assert_array_equal(B, expected_B0)
    np.testing.assert_array_equal(sigma2, np.ones(p, dtype=dtype))

    B64 = expected_B0.astype(np.float64)
    tau = 1 / ((B64 ** 2).mean(axis=0) + 1 / n)
    tol = 5e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(np.exp(log_delta), tau / np.r_[1., tau[:-1]], rtol=tol)
    gamma = jax.random.gamma(phi_key, (nu + 1) / 2, shape=(p, K), dtype=dtype)
    expected_phi = 2 * np.asarray(gamma) / (nu + tau * B64 ** 2)
    np.testing.assert_allclose(phi, expected_phi, rtol=tol)

    # Reconstruct the first Gaussian draws using unscaled precision matrices.
    first_key = jax.random.split(chain_key, 2)[0]
    ke, _, ks, kb = jax.random.split(first_key, 4)
    z_eta = np.asarray(jax.random.normal(ke, (K, n), dtype=dtype))
    P = np.eye(K) + B64.T @ B64
    eta = (np.linalg.solve(P, B64.T @ X.T)
           + np.linalg.solve(np.linalg.cholesky(P).T, z_eta))
    z_B = np.asarray(jax.random.normal(kb, (p, K), dtype=dtype))
    expected_B = np.empty_like(B64)
    for j in range(p):
        P = eta @ eta.T + np.diag(expected_phi[j] * tau)
        expected_B[j] = (np.linalg.solve(P, eta @ X[:, j])
                         + np.linalg.solve(np.linalg.cholesky(P).T, z_B[j]))
    np.testing.assert_allclose(fit["B"][0], expected_B, rtol=tol, atol=tol)
    residuals = X.T - expected_B @ eta
    g = np.asarray(jax.random.gamma(ks, 1 + n / 2, shape=(p,), dtype=dtype))
    expected_s2 = (0.3 + 0.5 * (residuals ** 2).sum(axis=1)) / g
    np.testing.assert_allclose(fit["sigma2"][0], expected_s2, rtol=tol, atol=tol)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_standard_normal_seeds_and_timings(precision):
    X = np.random.default_rng(11).normal(size=(7, 5))
    original = get_precision()

    def fit(seed, init_seed):
        return GibbsMGP(
            K=3, precision=precision, init_method="standard_normal",
            n_iter=9, burn_in=2, thin=2, seed=seed, init_seed=init_seed,
            verbose=False,
        ).fit(X)

    first, second = fit(21, 31), fit(21, np.int64(31))
    assert first.initialization_method_ == "standard_normal"
    assert first.precision_used_ == precision
    assert first.B_samples_.shape == (3, 5, 3)
    for field in ("B_samples_", "sigma2_samples_", "eta_last_", "D_last_"):
        value = getattr(first, field)
        assert value.dtype == np.dtype(precision)
        np.testing.assert_array_equal(value, getattr(second, field))
    for other in (fit(22, 31), fit(21, 32)):
        assert not np.array_equal(first.B_samples_, other.B_samples_)
    for name in ("initialization_sec", "compile_sec", "sampling_sec", "runtime_sec"):
        value = getattr(first, name + "_")
        assert value == first.raw_output_[name]
        assert np.isfinite(value) and value >= 0
    assert 0 < first.sampling_sec_ <= first.runtime_sec_
    assert get_precision() == original


@pytest.mark.parametrize("bad_seed", [-1, True, np.bool_(True), 2.5, None])
def test_standard_normal_rejects_invalid_init_seed(bad_seed):
    with pytest.raises(ValueError, match="init_seed"):
        GibbsMGP(K=2, init_method="standard_normal", init_seed=bad_seed,
                 n_iter=2, burn_in=1, thin=1).fit(np.eye(3))


def test_sampling_time_includes_both_phases_but_excludes_keys_and_host_checks(monkeypatch):
    driver = import_module("mgp._gs.GS_MGP")
    monkeypatch.setattr(driver, "_CHUNK", 2)
    clock = 0.0
    wait, audit = jax.block_until_ready, driver._audit_host

    def timed_wait(tree):
        nonlocal clock
        result = wait(tree)
        # Simulate slow key preparation and distinct burn/keep kernel times.
        if isinstance(tree, jax.Array):
            clock += 10
        elif len(tree) == 4:
            clock += 1
        else:
            clock += 2
        return result

    def timed_audit(*args, **kwargs):
        nonlocal clock
        audit(*args, **kwargs)
        clock += 100

    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(jax, "block_until_ready", timed_wait)
    monkeypatch.setattr(driver, "_audit_host", timed_audit)
    out = GS_MGP(np.eye(3), 2, n_iter=8, burn_in=3, thin=2, seed=2, verbose=False)
    # Two burn chunks (2, 1) and three keep chunks (2, 2, 1), including the tail.
    assert out["sampling_sec"] == 2 * 1 + 3 * 2
    assert out["runtime_sec"] == out["sampling_sec"] + 5 * (10 + 100)
