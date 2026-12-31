# SPDX-License-Identifier: GPL-2.0-only
"""Direct FP32 Gaussian draws, adapted from SRSR_GS (e6f0bc0)."""
from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular


class Failure(IntEnum):
    # Keep existing diagnostic codes. Codes 3 and 4 belonged to the QR path.
    INPUT = 1
    SCALE = 2
    INNOVATION = 5
    SAMPLE = 6
    PIVOT = 7


class GaussianInfo(NamedTuple):
    failure: jax.Array
    row: jax.Array = -1
    pivot: jax.Array = 0.


def residual_sd(sigma2):
    """Apply the MGP variance floor before taking the square root."""
    return jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(sigma2.dtype).tiny ** 0.5))


def product(a, b):
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)


def finite(a):
    """One flag per system, with the last two axes indexing the matrix."""
    return jnp.all(jnp.isfinite(a), axis=(-2, -1))


def sample(P, rhs, Z, inputs_ok, scale_ok, *, prior_scale=None):
    """Solve one shared score system or a batch of whitened loading systems."""
    L = jnp.linalg.cholesky(P)
    y = solve_triangular(L, rhs, lower=True)
    draw = solve_triangular(L, y + Z, lower=True, trans="T")
    # An infinite precision can produce a finite zero after the solves.
    diag = jnp.diagonal(L, axis1=-2, axis2=-1)
    if prior_scale is not None:
        # Reject a deterministic RHS at risk of flushing to zero before
        # multiplication by a large prior scale, independently of Z.
        magnitude = jnp.abs(y[..., 0])
        tiny = jnp.finfo(P.dtype).tiny
        lost = (prior_scale > 1) & (magnitude > 0) & (magnitude < tiny * diag)
        scale_ok &= ~jnp.any(lost, axis=-1)
        draw = prior_scale[..., None] * draw

    # A finite Cholesky factor can still lose a nearly collinear direction.
    # This inexpensive cancellation guard is heuristic, not an error bound.
    pivot = jnp.min(diag**2 / jnp.diagonal(P, axis1=-2, axis2=-1), axis=-1)
    unresolved = pivot <= 64 * jnp.finfo(P.dtype).eps
    system_ok = scale_ok & finite(P) & finite(rhs)
    sample_ok = jnp.isfinite(pivot) & jnp.all(diag > 0, axis=-1) & finite(draw)
    codes = jnp.select(
        [~inputs_ok, ~finite(Z), ~system_ok, ~sample_ok, unresolved],
        [Failure.INPUT, Failure.INNOVATION, Failure.SCALE, Failure.SAMPLE, Failure.PIVOT],
        default=0,
    ).astype(jnp.int32)

    # Invalidate the whole draw so a failure survives thinning and burn-in.
    # Only the separate diagnostic scan needs the first bad row.
    failed = jnp.any(codes != 0)
    if codes.ndim:
        first = jnp.argmax(codes != 0)
        code, row = codes[first], jnp.where(failed, first, -1)
        pivot = pivot[first]
    else:
        code, row = codes, -1
    pivot = jnp.where(jnp.isfinite(pivot), pivot, 0.)
    return jnp.where(failed, jnp.nan, draw), GaussianInfo(code, row, pivot)
