"""
B_sample.py  (JAX, working precision)

Loading-matrix step of the Gibbs sampler (Step 1 of Section 3.1 in
Bhattacharya & Dunson, 2011, "Sparse Bayesian infinite factor models",
Biometrika 98, 291-306): sample each row B_j (j = 1, ..., p) of the
factor loading matrix B = Lambda (p x K) independently from its Gaussian
full conditional

    B_j | X_{.j}, eta, D_j, sigma_j^2
        ~ N_K(Lam_j^{-1} b_j, Lam_j^{-1}),

    Lam_j = eta eta^T / sigma_j^2 + D_j^{-1},   D_j^{-1} = diag(phi_j1 tau_1, ..., phi_jK tau_K),
    b_j   = eta X_{.j} / sigma_j^2.

The multiplicative gamma process prior enters through the diagonal
prior precision D_j^{-1}.  Write w_jk = 1/sqrt(phi_jk tau_k) for the
prior standard deviation of B_jk and W_j = diag(w_j), so D_j = W_j^2.

Conventions (shared with the whole pipeline):
    eta    : (K, n) latent factor matrix, column i is eta_i (as returned
             by eta_sample.py; matches the paper's eta eta^T, eta X_{.j}
             notation in this step).
    D      : (p, K) matrix with entries w_jk = 1/sqrt(phi_jk tau_k), the
             prior standard deviations, i.e. EXACTLY the output of
             Shrinkage.prior_scales().  The prior precision enters as
             diag(w_j)^{-2} = diag(phi_jk tau_k).
    sigma2 : (p,) diagonal variances of Omega, as produced by
             Sigma2_sample.py.
    return : (p, K) matrix, row j is the drawn B_j.

The draw uses the whitened coordinates B_j = W_j gamma_j.  Compute
G = eta eta^T and H = eta X once for all rows (implicitly in FP32).  Each row has precision
and right-hand side in these coordinates given by

    M_j = I_K + W_j G W_j / sigma_j^2 = W_j Lam_j W_j,
    h_j = W_j H_{.j} / sigma_j^2 = W_j b_j.

With L_j L_j^T = M_j and independent z_j ~ N_K(0, I_K), draw

    gamma_j = L_j^{-T} (L_j^{-1} h_j + z_j),
    B_j     = W_j gamma_j.

The whitened draw has mean M_j^{-1} h_j and covariance
L_j^{-T} L_j^{-1} = M_j^{-1}.  Mapping back gives the required
conditional mean W_j M_j^{-1} W_j b_j = Lam_j^{-1} b_j and covariance
W_j M_j^{-1} W_j = Lam_j^{-1}.  This uses p K standard normals.

Whitening avoids forming 1/w_jk^2, which can overflow for strongly
shrunk coordinates.  The formulas in terms of G, H and W_j extend
continuously to zero scales.  At w_jk = 0 the corresponding coordinate
decouples in M_j and the returned B_jk is zero.

The direct FP32 Cholesky draw is adapted from SRSR_GS (e6f0bc0,
srsr_gs/loading.py) with MGP's zero scales, variance floor and random key.

JAX-specific notes
------------------
* Inputs are coerced to the working dtype (float32 by default),
  selected by ``mgp.set_precision`` or the estimator's ``precision``.
* Both triangular solves are batched over p rows.  Each right-hand
  side is a (K, 1) column vector.
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

from . import _gaussian as gaussian

__all__ = ["B_sample"]

_F64 = jnp.float64  # package working precision (x64 enabled at import)


@jax.jit
def _sample_loadings(X, E, w, sigma2, Z):
    """Use the raw score Gram matrix for all p prior-whitened systems."""
    sigma = gaussian.residual_sd(sigma2)[:, None]
    Y = X.T / sigma
    gram = gaussian.product(E, E.T)
    cross = gaussian.product(Y, E.T)
    scales = w / sigma
    # A zero MGP scale removes its coordinate even if an unused product overflows.
    active = w > 0
    scaled = scales[:, :, None] * gram * scales[:, None, :]
    P = jnp.where(active[:, :, None] & active[:, None, :], scaled, 0.)
    P = P + jnp.eye(E.shape[0], dtype=X.dtype)
    rhs = jnp.where(active, scales * cross, 0.)

    inputs_ok = (gaussian.finite(E) & jnp.all(jnp.isfinite(X), axis=0)
                 & jnp.all(jnp.isfinite(w) & (w >= 0), axis=1)
                 & jnp.isfinite(sigma2) & (sigma2 >= 0))
    # A nonzero score row can vanish when squared before scaling by w/sigma.
    vanished = (jnp.diag(gram) == 0) & jnp.any(E != 0, axis=1)
    scale_ok = jnp.all(jnp.isfinite(Y), axis=1) & ~jnp.any(vanished & active, axis=1)
    draw, info = gaussian.sample(P, rhs[..., None], Z[..., None], inputs_ok, scale_ok,
                                 prior_scale=w)
    return draw[..., 0], info


def _draw_loadings_checked(key, X, D, eta, sigma2):
    z = jax.random.normal(key, D.shape, dtype=X.dtype)
    return _sample_loadings(X, eta, D, sigma2, z)


def B_sample(
    key: jax.Array,
    X: jax.Array,
    D: jax.Array,
    eta: jax.Array,
    sigma2: jax.Array,
) -> jax.Array:
    r"""One exact draw of the loading matrix B given (eta, D, sigma2).

    Parameters
    ----------
    key : jax.random.PRNGKey
    X : array-like, shape (n, p)
        Data matrix.
    D : array-like, shape (p, K)
        Prior standard deviations w_jk = 1/sqrt(phi_jk tau_k), i.e. the
        output of Shrinkage.prior_scales().  Must be nonnegative
        (guaranteed by the producer); entries are clipped from above at
        exp(34.5) ~ 9.6e14 by the producer, and exact zeros decouple
        the coordinate gracefully (see module docstring).
    eta : array-like, shape (K, n)
        Latent factors, column i is eta_i (output of eta_sample()).
    sigma2 : array-like, shape (p,)
        Diagonal variances of Omega.  The conditional uses variances
        floored at tiny**0.5 (~1.1e-19 in float32, ~1.5e-154 in
        float64) to limit the magnitude of inverse variances.

    Returns
    -------
    jnp.ndarray, shape (p, K)
        The drawn loading matrix in the working dtype (float32 by
        default); rows are independent across j.
    """
    X = jnp.asarray(X, dtype=_F64)
    D = jnp.asarray(D, dtype=_F64)
    eta = jnp.asarray(eta, dtype=_F64)
    sigma2 = jnp.asarray(sigma2, dtype=_F64)

    if X.dtype == jnp.float32:
        return _draw_loadings_checked(key, X, D, eta, sigma2)[0]

    p, K = X.shape[1], eta.shape[0]

    s2 = jnp.maximum(sigma2, jnp.finfo(_F64).tiny ** 0.5)

    # ---- whitened system M_j = (w_j w_j^T) . (G / sigma_j^2) + I_K --------
    # G = eta eta^T formed once and reused by all p rows (replaces the
    # O(p K^2 n) batched outer product and O(p K n) intermediate C).
    G = eta @ eta.T                                            # (K, K)
    M = D[:, :, None] * D[:, None, :] * (G / s2[:, None, None])
    M = M + jnp.eye(K, dtype=_F64)                             # M_j += I_K

    rhs = D * ((eta @ X) / s2).T                             # (p, K)
    L = jnp.linalg.cholesky(M)                                # (p, K, K)
    y = jsla.solve_triangular(L, rhs[..., None], lower=True)
    z = jax.random.normal(key, (p, K), dtype=_F64)
    gamma = jsla.solve_triangular(L, y + z[..., None], lower=True, trans="T")
    return D * gamma.squeeze(-1)
