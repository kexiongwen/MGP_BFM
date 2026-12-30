# SPDX-License-Identifier: GPL-2.0-only
"""FP32 Gaussian draws with relative screening and equilibrated QR.

Adapted from SRSR_GS (fe147b4, srsr_gs/_gaussian.py). The caller supplies
the innovation from MGP's existing stream. No branch draws another one.
"""
from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular


# Empirical screening threshold for unit-diagonal systems, not an error bound.
THRESHOLD = 1.e-3


class Failure(IntEnum):
    INPUT = 1
    SCALE = 2
    QR_FACTOR = 3
    QR_SOLVE = 4
    INNOVATION = 5
    SAMPLE = 6


class Risk(IntEnum):
    GRAM = 1
    SPECTRUM = 2
    CHOLESKY = 3
    PIVOT = 4
    SOLVE = 5


class GaussianInfo(NamedTuple):
    """The pivot is the selected factor's minimum over the entire batch.

    It is L_kk^2 / P_kk for Cholesky, |R_kk| for QR. A failure and its
    triggering risk may concern different rows. Shared systems use -1.
    """
    failure: jax.Array
    risk: jax.Array
    row: jax.Array
    pivot: jax.Array
    risk_row: jax.Array = -1


def residual_sd(sigma2):
    """Use MGP's original variance floor for both factorizations."""
    return jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(sigma2.dtype).tiny ** 0.5))


def product(a, b):
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)


def diagonal(d):
    return d[..., None, :] * jnp.eye(d.shape[-1], dtype=d.dtype)


def finite(a):
    """One flag per system (the last two axes are matrix axes)."""
    return jnp.all(jnp.isfinite(a), axis=(-2, -1))


def _first(codes):
    """First nonzero code and its row, or -1 for a shared system."""
    if codes.ndim == 0:
        return codes, jnp.int32(-1)
    i = jnp.argmax(codes != 0).astype(jnp.int32)
    return codes[i], jnp.where(codes[i] != 0, i, -1)


def augmented_qr(U, d, Y, Z):
    """Factor [A; I] S = [U; diag(d)] = Q R for S = diag(d).

    R.T R = S P S, so after fixing the signs the caller's S times the
    returned draw has the same mean and noise transform as the direct
    Cholesky draw. Loading rows additionally undo prior whitening.
    """
    k = d.shape[-1]
    # With explicit reduced Q, a Householder diagonal computed as 1 - tau
    # can lose a small yet significant data entry. Put K zero rows in the
    # pivot positions. They affect neither the precision nor the RHS.
    prior = diagonal(d)
    design = jnp.concatenate((jnp.zeros_like(prior), U, prior), axis=-2)
    q, r = jnp.linalg.qr(design, mode="reduced")
    diag = jnp.diagonal(r, axis1=-2, axis2=-1)
    # Make R = chol(H).T in exact arithmetic, including the sign of the noise.
    sign = jnp.where(diag < 0, -jnp.ones_like(diag), jnp.ones_like(diag))
    r = sign[..., :, None] * r
    qt = jnp.swapaxes(q[..., k:-k, :], -1, -2)
    mean = sign[..., :, None] * product(qt, Y)

    # Columns have unit norm. Reject unresolved rank and check a lower bound
    # on cond_inf(R) with a deterministic probe, without inverting the factor.
    eps = jnp.finfo(U.dtype).eps
    pivot = jnp.min(jnp.abs(diag), axis=-1)
    probe = jnp.where(jnp.arange(k) % 2, -1., 1.).astype(U.dtype)
    probe = jnp.broadcast_to(probe, d.shape)[..., None]
    rank_ok = finite(r) & (pivot > k * eps)
    safe_r = jnp.where(rank_ok[..., None, None], r, jnp.eye(k, dtype=r.dtype))
    inv_probe = solve_triangular(safe_r, probe, lower=False)
    r_norm = jnp.max(jnp.sum(jnp.abs(safe_r), axis=-1), axis=-1)
    bound = r_norm * jnp.max(jnp.abs(inv_probe), axis=(-2, -1))
    rank_ok &= jnp.isfinite(bound) & (bound * eps < 0.01)

    rhs = mean + Z
    x = solve_triangular(safe_r, rhs, lower=False)
    residual = product(safe_r, x) - rhs
    # Normwise backward error of each right-hand side, including zero RHS.
    scale = jnp.maximum(jnp.max(jnp.abs(x), axis=-2), jnp.max(jnp.abs(rhs), axis=-2))
    relative = jnp.max(jnp.abs(residual), axis=-2) / jnp.where(scale > 0, scale, 1.)
    solved = finite(mean) & finite(x) & jnp.all(relative <= 16 * k * eps, axis=-1)
    failure = jnp.where(~rank_ok, Failure.QR_FACTOR, jnp.where(solved, 0, Failure.QR_SOLVE))
    return x, failure.astype(jnp.int32), pivot


def sample(P, rhs, Z, lower_bound, threshold, invalid, qr, *, prior_scale=None):
    """Use one branch for the entire batch. All RHS arrays end in (K, nrhs).

    Factor P = I + A.T A directly with rhs = A.T Y. Only the risk screen
    and the augmented QR use unit-diagonal coordinates. The QR callback
    undoes its own scaling. Both branches return draws in original units.
    Branch selection is independent of the realized innovation.
    """
    invalid = invalid.astype(jnp.int32)
    zero = jnp.zeros_like(invalid)
    nan = jnp.asarray(jnp.nan, P.dtype)

    def finish(x, failures, risks, pivot):
        failure, bad_row = _first(failures)
        risk, risk_row = _first(risks)
        row = jnp.where(failure != 0, bad_row, risk_row)
        info = GaussianInfo(failure, risk, row, jnp.min(pivot), risk_row)
        return jnp.where(failure == 0, x, nan), info

    def reject():
        return finish(jnp.zeros_like(Z), invalid, zero, nan)

    def attempt():
        # Do not feed non-finite matrices into a spectral decomposition.
        valid = finite(P) & finite(rhs)
        bound = lax.cond(jnp.all(valid), lower_bound,
                         lambda: jnp.zeros_like(invalid, dtype=P.dtype))
        unsafe = ~jnp.isfinite(bound) | (bound <= threshold)
        risks = jnp.where(~valid, Risk.GRAM, jnp.where(
            jnp.all(valid) & unsafe, Risk.SPECTRUM, 0))

        def factor():
            L = jnp.linalg.cholesky(P)
            diag = jnp.diagonal(L, axis1=-2, axis2=-1)
            pivot = jnp.min(diag**2 / jnp.diagonal(P, axis1=-2, axis2=-1), axis=-1)
            ok = finite(L) & (pivot > 0)
            mean = solve_triangular(L, rhs, lower=True)
            solved = finite(mean)
            if prior_scale is not None:
                # A term in the back substitution can flush to zero before
                # multiplication by a large prior scale restores its magnitude.
                # Screen the deterministic RHS only, never the random draw.
                magnitude = jnp.abs(mean[..., 0])
                tiny = jnp.finfo(P.dtype).tiny
                at_risk = (prior_scale > 1.) & (magnitude > 0.) & (magnitude < tiny * diag)
                solved &= ~jnp.any(at_risk, axis=-1)
            reasons = jnp.where(~ok, Risk.CHOLESKY, jnp.where(
                pivot <= threshold, Risk.PIVOT, jnp.where(solved, 0, Risk.SOLVE)))
            return L, mean, reasons.astype(jnp.int32), pivot

        def skip():
            return P, rhs, risks.astype(jnp.int32), bound

        L, mean, risks, pivot = lax.cond(jnp.any(risks != 0), skip, factor)

        def cholesky_draw():
            draw = solve_triangular(L, mean + Z, lower=True, trans="T")
            if prior_scale is not None:
                draw = prior_scale[..., :, None] * draw
            return draw, zero, pivot

        draw, failures, pivot = lax.cond(jnp.any(risks != 0), qr, cholesky_draw)
        failures = jnp.where((failures == 0) & ~finite(draw), Failure.SAMPLE, failures)
        return finish(draw, failures, risks, pivot)

    invalid = jnp.where((invalid == 0) & ~finite(Z), Failure.INNOVATION, invalid)
    return lax.cond(jnp.any(invalid != 0), reject, attempt)
