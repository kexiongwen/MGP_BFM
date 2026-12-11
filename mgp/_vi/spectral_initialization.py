"""Spectral initialization with noise-scaled variational covariances.

The SVD and seed statistics are computed on the host in float64; the
returned variational state uses the package working precision. The LH_BFM
spectral starts and the ML PPCA start supply different loading and noise
seeds to the same MGP variational updates and initial ELBO.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .._spectral import _positive_floating, ppca_seeds, spectral_seeds
from .B import log_det_V
from .eta import update_eta
from .shrinkage import initial_rates, update_shrinkage
from .sigma2 import mean_inverse, update_sigma2

__all__ = ["spectral_initialization"]

_F64 = jnp.float64  # package working precision (rewritten by mgp._precision)


def spectral_initialization(
    X: jax.Array,
    K: int,
    nu: float,
    alpha_omega: jax.Array,
    alpha_delta: jax.Array,
    a_sigma: float,
    b_sigma: float,
    *,
    seed: int = 2026,
    varimax: bool = False,
) -> dict:
    """Build a self-consistent MGP variational state from spectral seeds.

    ``X`` is prepared data and is never centered again.  Every variable must
    have nonzero sample variation in the working precision.  The retained
    spectral rank is ``min(K, numerical_rank(X))``. Surplus columns start
    with zero means and the same per-variable variances as the retained
    columns. ``initial_state`` handling remains in the CAVI driver.
    """
    if not isinstance(varimax, (bool, np.bool_)):
        raise ValueError(f"varimax must be a boolean, got {varimax!r}")
    return initialize_cavi(
        X, K, nu, alpha_omega, alpha_delta, a_sigma, b_sigma,
        method="spectral_varimax" if varimax else "spectral", seed=seed,
    )


def initialize_cavi(
    X, K, nu, alpha_omega, alpha_delta, a_sigma, b_sigma, *, method, seed,
) -> dict:
    """Build the cold-start state for the method selected by the CAVI driver."""
    dtype = np.dtype(_F64)
    scalars = {}
    for name, value in (
        ("nu", nu), ("a_sigma", a_sigma), ("b_sigma", b_sigma),
    ):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be positive and finite, got {value!r}")
        try:
            scalar = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{name} must be positive and finite, got {value!r}"
            ) from exc
        if not np.isfinite(scalar) or scalar <= 0:
            raise ValueError(f"{name} must be positive and finite, got {value!r}")
        scalars[name] = scalar
    nu, a_sigma, b_sigma = (scalars[name] for name in ("nu", "a_sigma", "b_sigma"))
    nu_seed = _positive_floating(nu, "nu", dtype)
    a_sigma_seed = _positive_floating(a_sigma, "a_sigma", dtype)
    b_sigma_seed = _positive_floating(b_sigma, "b_sigma", dtype)

    if method == "ppca":
        seeds = ppca_seeds(X, K, dtype=dtype)
    else:
        seeds = spectral_seeds(
            X, K, seed=seed, dtype=dtype, varimax=(method == "spectral_varimax"),
            zero_tail=True,
        )
    mu_seed, _, variance_seed, precision_seed, diagnostics = seeds
    alpha_omega = np.asarray(alpha_omega)
    if alpha_omega.shape != ():
        raise ValueError(f"alpha_omega must be a scalar, got {alpha_omega.shape}")
    alpha_omega = _positive_floating(alpha_omega, "alpha_omega", dtype)
    alpha_delta = np.asarray(alpha_delta)
    if alpha_delta.shape != (K,):
        raise ValueError(f"alpha_delta must have shape ({K},), got {alpha_delta.shape}")
    alpha_delta = _positive_floating(alpha_delta, "alpha_delta", dtype)

    mu = jnp.asarray(mu_seed, dtype=_F64)
    V = (jnp.asarray(variance_seed, dtype=_F64)[:, None, None]
         * jnp.eye(K, dtype=_F64)[None, :, :])
    if isinstance(X, jax.Array) and X.dtype == dtype:
        X_device = X
    else:
        X_device = jnp.asarray(np.asarray(X, dtype=np.float64).astype(dtype, copy=False))
    W, Phi, S, elbo_eta, ok_eta = update_eta(
        X_device, mu, V, jnp.asarray(precision_seed, dtype=_F64)
    )
    beta_delta0 = initial_rates(jnp.asarray(alpha_delta, dtype=_F64))
    beta_omega, rho, beta_delta, log_mbar, elbo_shrink = update_shrinkage(
        mu, V, beta_delta0, jnp.asarray(nu_seed, dtype=_F64),
        jnp.asarray(alpha_delta, dtype=_F64),
        jnp.asarray(alpha_omega, dtype=_F64),
    )
    alpha_n, beta, elbo_sigma2 = update_sigma2(
        X_device, W, Phi, mu, V,
        jnp.asarray(a_sigma_seed, dtype=_F64),
        jnp.asarray(b_sigma_seed, dtype=_F64), S=S,
    )
    c = mean_inverse(alpha_n, beta)
    ldV, ok_V = log_det_V(V)
    elbo_var = elbo_eta + 0.5 * ldV.sum() + elbo_shrink + elbo_sigma2

    state = {
        "mu": mu, "V": V, "W": W, "Phi": Phi, "S": S,
        "alpha_n": alpha_n, "beta": beta, "c": c,
        "beta_omega": beta_omega, "rho": rho,
        "beta_delta": beta_delta, "log_mbar": log_mbar,
        "elbo_var": elbo_var, "ok": ok_eta & ok_V,
    }
    bad = [name for name, value in state.items()
           if name != "ok" and not np.isfinite(np.asarray(value)).all()]
    if bad:
        raise FloatingPointError(
            f"{method} initialization produced non-finite "
            f"{', '.join(bad)}; rescale the data or hyperparameters"
        )
    state["initialization_info"] = diagnostics
    return state
