"""Spectral loading and noise seeds shared by the MGP estimators.

Adapted from kexiongwen/LH_BFM at commit
57f74c3c2aca90b44b0210f0917854c389223ef6.  The shrinkage-prior-specific
initialization state is built separately by :mod:`mgp._vi` and :mod:`mgp._gs`.
"""

from numbers import Integral

import jax.numpy as jnp
import numpy as np


_NOISE_FLOOR_FRACTION = 0.05
_TAIL_ENERGY_FRACTION = 0.01


def _positive_floating(values, name, dtype, method="spectral"):
    """Require finite, normal positive scales in the inference precision."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=dtype)
    if not np.isfinite(result).all() or np.any(result < np.finfo(dtype).tiny):
        raise ValueError(
            f"{method} initialization requires {name} to be finite and "
            f"positive normal {dtype.name} values; rescale the data or "
            "hyperparameters"
        )
    return result


def _prepared_host_matrix(X, dtype, *, min_rows, method):
    """Round to the inference precision before performing a host float64 SVD."""
    try:
        X64 = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("X must be a finite two-dimensional numeric array") from exc
    if X64.ndim != 2 or X64.shape[0] < min_rows or X64.shape[1] < 1:
        raise ValueError(
            f"{method} initialization requires X with shape (n, p), "
            f"n >= {min_rows} and p >= 1; got {X64.shape}"
        )
    if not np.isfinite(X64).all():
        raise ValueError("X must contain only finite values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        X_prepared = X64.astype(dtype)
    if not np.isfinite(X_prepared).all():
        raise ValueError(f"X overflows {dtype.name}; rescale the data")
    # Match the inference precision without rounding float64 calls through
    # float32 a second time.
    return X_prepared.astype(np.float64, copy=False)


def _thin_svd(X64, dtype):
    _, singular_values, right_vectors = np.linalg.svd(X64, full_matrices=False)
    if not np.isfinite(singular_values).all():
        raise ValueError("SVD produced non-finite singular values; rescale the data")
    rank_tolerance = max(X64.shape) * np.finfo(dtype).eps * singular_values[0]
    numerical_rank = int(np.count_nonzero(singular_values > rank_tolerance))
    return singular_values, right_vectors, numerical_rank, rank_tolerance


def spectral_seeds(X, K, *, seed=2026, dtype, varimax=False, zero_tail=False):
    """Build sorted loading means and per-variable seeds from prepared data.

    ``X`` has shape ``(n, p)`` and is not centered or scaled again.  The SVD
    and seed statistics use host float64 after coercing the prepared data to
    the inference ``dtype``.  Only columns beyond the numerical data rank use
    the local NumPy random generator. With ``zero_tail=True`` their means
    stay at zero.

    Returns ``(mu, noise_seed, variance_seed, precision_seed, info)``.  The
    first four values are NumPy arrays in the inference dtype: ``mu`` has
    shape ``(p, K)`` and the other arrays have shape ``(p,)``.  The latter
    contain noise, ``noise / n`` and inverse noise, each rounded separately
    from its host seed.
    """
    dtype = np.dtype(dtype)
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, Integral) or K < 1:
        raise ValueError(f"K must be a positive integer, got {K!r}")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, Integral) or seed < 0):
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")
    if not isinstance(varimax, (bool, np.bool_)):
        raise ValueError(f"varimax must be a boolean, got {varimax!r}")
    K, seed = int(K), int(seed)
    X64 = _prepared_host_matrix(X, dtype, min_rows=2, method="spectral")
    n, p = X64.shape
    constant_columns = np.flatnonzero(np.ptp(X64, axis=0) == 0.0)
    if constant_columns.size:
        preview = constant_columns[:10].tolist()
        suffix = " ..." if constant_columns.size > 10 else ""
        raise ValueError(
            "spectral initialization requires nonzero-variance variables; "
            f"constant column indices: {preview}{suffix}. Remove or handle "
            "these variables before fitting."
        )

    # Thin SVD avoids constructing a p x p sample covariance matrix.
    singular_values, right_vectors, numerical_rank, rank_tolerance = _thin_svd(X64, dtype)
    r = min(K, numerical_rank)
    if r < 1:
        raise ValueError(
            f"X has no resolved nonzero singular direction in {dtype.name}; "
            "rescale the data or reduce its dimensions"
        )
    mu64 = np.zeros((p, K), dtype=np.float64)
    mu64[:, :r] = right_vectors[:r].T * (singular_values[:r] / np.sqrt(n))

    # Fix the noise seeds before rotating or perturbing the loading means.
    second_moment_x = np.einsum("ij,ij->j", X64, X64) / n
    explained = np.einsum("jk,jk->j", mu64, mu64)
    noise64 = np.maximum(
        second_moment_x - explained,
        _NOISE_FLOOR_FRACTION * second_moment_x,
    )
    noise_seed = _positive_floating(noise64, "noise seeds", dtype)
    variance_seed = _positive_floating(
        noise64 / n, "loading covariance diagonals", dtype
    )
    precision_seed = _positive_floating(1.0 / noise64, "noise seed precisions", dtype)

    varimax_n_iter = 0
    if varimax and r > 1:
        from ._rsp.kernels.varimax import varimax_batch

        spectral_loadings = jnp.asarray(mu64[:, :r], dtype=dtype)
        rotated, _, iterations = varimax_batch(
            spectral_loadings[None, :, :], polar="svd", return_n_iter=True,
        )
        mu64[:, :r] = np.asarray(rotated[0])
        varimax_n_iter = int(iterations[0])

    tail_columns = K - r
    if tail_columns and not zero_tail:
        rng = np.random.default_rng(seed)
        tail_scale = np.sqrt(
            noise64 * min(1.0 / n, _TAIL_ENERGY_FRACTION / tail_columns)
        )
        mu64[:, r:] = tail_scale[:, None] * rng.standard_normal((p, tail_columns))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mu_seed = mu64.astype(dtype)
    if not np.isfinite(mu_seed).all():
        raise ValueError(f"spectral loading means overflow {dtype.name}; rescale the data")
    nonzero_columns = r if zero_tail else K
    if np.any(np.all(mu_seed[:, :nonzero_columns] == 0.0, axis=0)):
        raise ValueError(
            "a spectral initial loading column underflowed to zero in "
            f"{dtype.name}; rescale the data"
        )

    # Sort using the actual stored means/covariance diagonals.  V_j is
    # isotropic in k, so its coordinates need no explicit permutation.
    E2 = mu_seed.astype(np.float64) ** 2 + variance_seed.astype(np.float64)[:, None]
    column_sums = np.sqrt(np.sqrt(E2)).sum(axis=0)
    permutation = np.argsort(-column_sums, kind="stable")
    diagnostics = {
        "method": "spectral_varimax" if varimax else "spectral",
        "precision": dtype.name,
        "seed": seed,
        "numerical_rank": numerical_rank,
        "initial_rank": r,
        "tail_columns": tail_columns,
        "rank_tolerance": float(rank_tolerance),
        "rank_precision": dtype.name,
        "svd_precision": "float64",
        "noise_floor_fraction": _NOISE_FLOOR_FRACTION,
        "tail_energy_fraction": 0.0 if zero_tail else _TAIL_ENERGY_FRACTION,
        "covariance_scale": "noise_seed / n",
        "noise_seed_min": float(noise_seed.min()),
        "noise_seed_max": float(noise_seed.max()),
        "column_permutation": permutation.tolist(),
    }
    if varimax:
        diagnostics["varimax_n_iter"] = varimax_n_iter
    return mu_seed[:, permutation], noise_seed, variance_seed, precision_seed, diagnostics


def ppca_seeds(X, K, *, dtype):
    """Standard ML PPCA seeds on the prepared data, in principal-axis order.

    The covariance spectrum comes from X.T @ X / n. Retain at most d - 1
    directions for numerical rank d, so the discarded spectrum contains
    positive energy. The common ML noise variance averages that energy
    over *all* p - r discarded eigenvalues, including implicit zeros.
    Return the same array shapes and working dtype as spectral_seeds.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("PPCA initialization requires float32 or float64 precision")
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, Integral) or K < 1:
        raise ValueError(f"K must be a positive integer, got {K!r}")
    K = int(K)
    X64 = _prepared_host_matrix(X, dtype, min_rows=1, method="PPCA")
    n, p = X64.shape
    singular, right_vectors, numerical_rank, rank_tolerance = _thin_svd(X64, dtype)
    if numerical_rank < 2:
        raise ValueError(
            f"PPCA initialization requires numerical rank >= 2; got {numerical_rank} "
            f"in {dtype.name}. Check the data or use init_method='spectral_varimax' "
            "when the data have a resolved direction and nonconstant columns."
        )
    r = min(K, numerical_rank - 1)

    # Scaling by the leading discarded singular value lets the tail sum
    # use bounded terms, including when squaring a singular value would
    # overflow before division by n or p-r. A flat tail gives an exact
    # ratio of one when the thin SVD contains the full spectrum.
    relative_tail = singular[r:] / singular[r]
    mean_ratio_sq = (relative_tail @ relative_tail) / (p - r)
    tail_rms = singular[r] * np.sqrt(mean_ratio_sq)
    with np.errstate(over="ignore", under="ignore"):
        noise = np.square(tail_rms / np.sqrt(n))
    noise_seed = _positive_floating(noise, "noise variance", dtype, "PPCA")
    variance_seed = _positive_floating(
        noise / n, "loading covariance diagonals", dtype, "PPCA"
    )
    precision_seed = _positive_floating(1.0 / noise, "noise precision", dtype, "PPCA")

    # sqrt(s_i^2 - tail_rms^2) / sqrt(n), factored to avoid squaring a
    # large leading singular value or subtracting nearly equal squares.
    leading = singular[:r]
    relative_gap = np.maximum(leading - tail_rms, 0.0) / leading
    strengths = (leading / np.sqrt(n)) * np.sqrt(
        relative_gap * (1.0 + tail_rms / leading)
    )
    mu = np.zeros((p, K), dtype=dtype)
    with np.errstate(over="ignore", under="ignore"):
        mu[:, :r] = right_vectors[:r].T * strengths
    if not np.isfinite(mu).all():
        raise ValueError(f"PPCA loading means overflow {dtype.name}; rescale the data")
    if np.any((strengths > 0.0) & ~np.any(mu[:, :r] != 0.0, axis=0)):
        raise ValueError(
            f"a positive PPCA loading column underflowed in {dtype.name}; rescale the data"
        )

    info = {
        "method": "ppca",
        "precision": dtype.name,
        "numerical_rank": numerical_rank,
        "initial_rank": r,
        "tail_columns": K - r,
        "ppca_noise_variance": float(noise),
        "rank_tolerance": float(rank_tolerance),
        "rank_precision": dtype.name,
        "svd_precision": "float64",
        "covariance_scale": "noise_seed / n",
    }
    return (
        mu, np.full(p, noise_seed), np.full(p, variance_seed),
        np.full(p, precision_seed), info,
    )
