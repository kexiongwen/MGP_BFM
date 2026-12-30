"""
eta_sample.py  (JAX, working precision)

Latent-factor step of the Gibbs sampler (Step 3 of Section 3.1 in
Bhattacharya & Dunson, 2011, "Sparse Bayesian infinite factor models",
Biometrika 98, 291-306): sample the latent factors eta_i
(i = 1, ..., n) independently from their Gaussian full conditional

    eta_i | B, Omega, x_i ~ N_K(m_i, S),

    S   = (I_K + B^T Omega^{-1} B)^{-1},
    m_i = S B^T Omega^{-1} x_i.

Notation (paper Section 3; B denotes the paper's loading matrix Lambda):
    B     : p x K factor loading matrix
    Omega : p x p diagonal covariance, diag(sigma_1^2, ..., sigma_p^2)
    x_i   : p x 1 observation i (row i of the n x p data matrix X)

One Cholesky factorization of the precision serves all n observations.
Write C = B^T Omega^{-1/2}, L L^T = I_K + C C^T, and
h_i = C Omega^{-1/2} x_i.  For independent z_i ~ N_K(0, I_K), draw

    eta_i = L^{-T} (L^{-1} h_i + z_i).

The mean is S h_i and the covariance is L^{-T} L^{-1} = S.  Adding
the noise between the two triangular solves uses K n independent
standard normals and avoids forming the covariance matrix.

Orientation: the latent factors are returned as a (K, n) matrix whose
i-th COLUMN is eta_i.  This is the transpose of the paper's n x K eta
matrix and is the convention used throughout the pipeline: it gives
eta @ eta.T and eta @ X_{.j} without transposes in B_sample.py, and
eta.T @ B_j in Sigma2_sample.py.

FP32 uses the same precision solve when safe, with a scaled augmented
QR fallback adapted from SRSR_GS (fe147b4, srsr_gs/score.py).

JAX-specific notes
------------------
* Inputs are coerced to the working dtype (float32 by default),
  selected by ``mgp.set_precision`` or the estimator's ``precision``.
* Randomness is explicit: the function takes a jax.random.PRNGKey as
  its first argument.
* The function is jit/scan-compiled together with the rest of the sweep.
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

from . import _gaussian as gaussian

__all__ = ["eta_sample"]

_F64 = jnp.float64  # package working precision (x64 enabled at import)


def _score_qr(A, Y, Z):
    # Rebuild from A even if A.T @ A overflowed in the direct path.
    peak = jnp.maximum(1., jnp.max(jnp.abs(A), axis=0))
    scaled, base = A / peak, 1. / peak
    length = jnp.sqrt(base**2 + jnp.sum(scaled**2, axis=0))
    U, d = scaled / length, base / length
    x, failure, pivot = gaussian.augmented_qr(U, d, Y, Z)
    failure = jnp.where(jnp.all(d >= jnp.finfo(A.dtype).tiny), failure,
                        gaussian.Failure.SCALE)
    return d[:, None] * x, failure, pivot


@jax.jit
def _sample_scores(X, B, sigma2, Z, threshold):
    """Draw all score columns with a shared, unscaled precision factor."""
    inputs = (jnp.all(jnp.isfinite(X)) & jnp.all(jnp.isfinite(B))
              & jnp.all(jnp.isfinite(sigma2) & (sigma2 >= 0)))
    sigma = gaussian.residual_sd(sigma2)[:, None]
    A, Y = B / sigma, X.T / sigma
    representable = gaussian.finite(Y) & gaussian.finite(A)
    invalid = jnp.where(~inputs, gaussian.Failure.INPUT,
                        jnp.where(representable, 0, gaussian.Failure.SCALE))
    P = gaussian.product(A.T, A) + jnp.eye(B.shape[1], dtype=X.dtype)
    rhs = gaussian.product(A.T, Y)

    def lower_bound():
        # Keep the relative threshold independent of column units. Only the
        # small screening matrix is normalized, never the design or RHS.
        diag = jnp.diag(P)
        inv = 1. / jnp.sqrt(diag)
        eig = jnp.linalg.eigvalsh(inv[:, None] * P * inv)[0]
        return jnp.where(jnp.max(diag) > 1. / jnp.finfo(X.dtype).tiny, 0., eig)

    return gaussian.sample(P, rhs, Z, lower_bound, threshold, invalid,
                           lambda: _score_qr(A, Y, Z))


def _draw_scores_checked(key, X, B, sigma2):
    z = jax.random.normal(key, (B.shape[1], X.shape[0]), dtype=X.dtype)
    return _sample_scores(X, B, sigma2, z, gaussian.THRESHOLD)


def eta_sample(
    key: jax.Array,
    X: jax.Array,
    B: jax.Array,
    sigma2: jax.Array,
) -> jax.Array:
    r"""One exact draw of all latent factors eta_i | B, Omega, x_i.

    Parameters
    ----------
    key : jax.random.PRNGKey
    X : array-like, shape (n, p)
        Data matrix.
    B : array-like, shape (p, K)
        Factor loading matrix at the current iteration.
    sigma2 : array-like, shape (p,)
        Diagonal variances of Omega.  The conditional uses variances
        floored at tiny**0.5 (~1.1e-19 in float32, ~1.5e-154 in
        float64) to limit the magnitude of inverse standard deviations.

    Returns
    -------
    jnp.ndarray, shape (K, n)
        Column i is one draw of eta_i | B, Omega, x_i; columns are
        independent.  The dtype is the working dtype (float32 by
        default).  NOTE the (K, n) orientation (transpose of the
        paper's n x K eta matrix) -- see module docstring.
    """
    X = jnp.asarray(X, dtype=_F64)
    B = jnp.asarray(B, dtype=_F64)
    sigma2 = jnp.asarray(sigma2, dtype=_F64)

    if X.dtype == jnp.float32:
        return _draw_scores_checked(key, X, B, sigma2)[0]

    K = B.shape[1]
    s = jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(_F64).tiny ** 0.5))

    C = B.T / s                              # B^T Omega^{-1/2},  (K, p)
    Lam = C @ C.T
    Lam = Lam + jnp.eye(K, dtype=_F64)       # Lam = C C^T + I_K

    rhs = C @ (X / s).T                      # B^T Omega^{-1} X^T, (K, n)
    L = jnp.linalg.cholesky(Lam)
    y = jsla.solve_triangular(L, rhs, lower=True)
    z = jax.random.normal(key, (K, X.shape[0]), dtype=_F64)
    return jsla.solve_triangular(L, y + z, lower=True, trans="T")
