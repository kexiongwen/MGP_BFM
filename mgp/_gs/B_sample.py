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

In FP32 we first normalize score rows, then screen for relative loss
of precision. Risky batches use a column-scaled augmented QR. These
routines are adapted from SRSR_GS (fe147b4, srsr_gs/loading.py).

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
from jax import lax

from . import _gaussian as gaussian

__all__ = ["B_sample"]

_F64 = jnp.float64  # package working precision (x64 enabled at import)


def _loading_design(E, w, sigma):
    """Represent the unscaled design E.T W_j / sigma_j as F.T diag(t_j).

    Taking norms before the shared Gram product prevents a tiny score row
    from disappearing in E @ E.T before multiplication by a large w.
    """
    peak = jnp.max(jnp.abs(E), axis=1)
    unit = E / jnp.where(peak > 0, peak, 1.)[:, None]
    length = jnp.sqrt(jnp.sum(unit**2, axis=1))
    F = unit / jnp.where(length > 0, length, 1.)[:, None]

    # Normalize the pair (sigma, w * ||E_k||) without squaring large values.
    # A zero MGP scale decouples the coordinate even if the row norm
    # would overflow. Keep t=h=0 and d=1 in both design paths.
    inactive = (w == 0) | (peak == 0)
    size = jnp.where(inactive, 0., w * (peak * length))
    ordinary = jnp.isfinite(size) & ((size >= jnp.finfo(w.dtype).tiny) | inactive)

    def direct():
        scale = jnp.maximum(sigma, size)
        return size / sigma, sigma / scale, size / scale

    def scaled():
        # The product itself can overflow or underflow even when both
        # normalized weights are representable. Align exponents first.
        a, i = jnp.frexp(sigma)
        b, j = jnp.frexp(w)
        c, k = jnp.frexp(peak)
        exp = jnp.where(inactive, i, j + k)
        common = jnp.maximum(i, exp)
        x = jnp.ldexp(a, i - common)
        y = jnp.where(inactive, 0., jnp.ldexp(b * c * length, exp - common))
        return y / x, x, y

    # d and h are used only for scale checks, spectral screening and QR.
    t, a, b = lax.cond(jnp.all(ordinary), direct, scaled)
    norm = jnp.sqrt(a**2 + b**2)
    return F, t, a / norm, b / norm


def _loading_bound(C, d, h, threshold):
    # H_j = D_j^2 + G_j C G_j, G_j^2 = I - D_j^2. One spectral
    # decomposition bounds every row, including under a rank-deficient C.
    gamma = jnp.clip(jnp.linalg.eigvalsh(C)[0], 0., 1.)
    delta = jnp.min(d**2, axis=1)
    shared = gamma + (1. - gamma) * delta

    def tighten():
        diag = jnp.diag(C)
        off = jnp.abs(C - gaussian.diagonal(diag))
        radii = h * gaussian.product(h, off)
        discs = jnp.min(d**2 + h**2 * diag - radii, axis=1)
        return jnp.maximum(shared, discs)

    bound = lax.cond(jnp.any(shared <= threshold), tighten, lambda: shared)
    return jnp.where(delta < jnp.finfo(d.dtype).tiny, 0., bound)


def _loading_qr(F, h, d, Y, Z):
    """All rows take QR, in bounded batches with no new random draws."""
    def solve(args):
        weights, prior, y, z = args
        return gaussian.augmented_qr(F.T * weights[..., None, :], prior, y, z)

    if d.shape[0] <= 64:
        return solve((h, d, Y, Z))
    # Only the current batch materializes the padded augmented designs.
    return lax.map(solve, (h, d, Y, Z), batch_size=64)


@jax.jit
def _sample_loadings(X, E, w, sigma2, Z, threshold):
    sigma = gaussian.residual_sd(sigma2)[:, None]
    Y = X.T / sigma
    F, t, d, h = _loading_design(E, w, sigma)
    inputs = (jnp.all(jnp.isfinite(E)) & jnp.all(jnp.isfinite(X), axis=0)
              & jnp.all(jnp.isfinite(w) & (w >= 0), axis=1)
              & jnp.isfinite(sigma2) & (sigma2 >= 0))
    # Even if d is normal, w*d can vanish before the final multiplication,
    # erasing the conditional noise and potentially a representable mean.
    scale = w * d
    tiny = jnp.finfo(X.dtype).tiny
    representable = (jnp.all(jnp.isfinite(Y), axis=1) & gaussian.finite(F)
                     & jnp.all((d >= tiny) & jnp.isfinite(h)
                               & ((w == 0) | (scale >= tiny)) & jnp.isfinite(scale), axis=1))
    invalid = jnp.where(~inputs, gaussian.Failure.INPUT,
                        jnp.where(representable, 0, gaussian.Failure.SCALE))

    C = gaussian.product(F, F.T)
    # Zero rows have h=0. Give their unused directions unit diagonal so
    # they don't force the eigenvalue bound to zero for every loading.
    C = C + gaussian.diagonal((jnp.diag(C) == 0).astype(C.dtype))
    # Solve directly in prior-whitened coordinates, with unit prior precision.
    P = t[:, :, None] * C * t[:, None, :] + jnp.eye(E.shape[0], dtype=X.dtype)
    rhs = t * gaussian.product(Y, F.T)

    def qr():
        x, failure, pivot = _loading_qr(F, h, d, Y[..., None], Z[..., None])
        return scale[..., None] * x, failure, pivot

    draw, info = gaussian.sample(
        P, rhs[..., None], Z[..., None],
        lambda: _loading_bound(C, d, h, threshold), threshold, invalid,
        qr, prior_scale=w)
    return draw[..., 0], info


def _draw_loadings_checked(key, X, D, eta, sigma2):
    z = jax.random.normal(key, D.shape, dtype=X.dtype)
    return _sample_loadings(X, eta, D, sigma2, z, gaussian.THRESHOLD)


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
