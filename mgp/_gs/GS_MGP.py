"""
GS_MGP.py  (JAX port, working precision)

Gibbs sampler driver for the Bayesian infinite factor model with the
multiplicative gamma process (MGP) shrinkage prior (Bhattacharya &
Dunson, 2011, "Sparse Bayesian infinite factor models", Biometrika 98,
291-306, Section 3.1, fixed truncation level).

Each fixed-K sweep follows the block order of the authors' MATLAB sampler.
Step numbers below refer to the full conditionals in Section 3.1.

    1. eta_sample    : eta_i | B, Omega, x_i            (i = 1..n)   [Step 3]
    2. B_sample      : B_j | X_{.j}, eta, D, sigma_j^2  (j = 1..p)  [Step 1]
    3. shrinkage     : phi | B, tau [Step 4], then delta | B, phi [Step 5]
    4. sigma2_sample : sigma_j^{-2} | X_{.j}, B_j, eta  (j = 1..p)  [Step 2]

Model:
    x_i = B eta_i + eps_i,
    eta_i ~ N_K(0, I_K),
    eps_i ~ N_p(0, Omega),  Omega = diag(sigma_1^2, ..., sigma_p^2).

Prior (paper eq. (3)):
    B_jh | phi_jh, tau_h ~ N(0, (phi_jh tau_h)^{-1}),
    phi_jh ~ Ga(nu/2, nu/2),  tau_h = prod_{l<=h} delta_l,
    delta_1 ~ Ga(a1, 1),  delta_l ~ Ga(a2, 1),
    sigma_j^{-2} ~ Ga(a_sigma, b_sigma).

The paper's Step 6 (a Metropolis-Hastings update of a1, a2 under Ga(2,1)
hyperpriors) is deliberately NOT implemented: a1 and a2 are fixed input
hyperparameters.  The exact conditionals pi(a1, a2 | delta) are proper,
but at large p and overfitted K their normalizing constants (products of
Gamma functions raised to K-1) overflow floating point -- for p ~ 1000
and K = 50 the constant is of order 10^7105 -- so an MH chain is
numerically degenerate; fixing (a1, a2) is a deliberate simplification
(see Shrinkage.py).

Chain structure: the Markov state carried between sweeps is
(B, sigma2, phi, log_delta).  The latent factors eta are regenerated
every sweep from their exact full conditional given (B, sigma2) and are
not sampler state; the shrinkage block (phi, delta) IS state, because
the phi- and delta-conditionals depend on each other (unlike shrinkage
priors whose block regenerates in one marginal-then-conditional pass).  delta is carried as log delta -- tau = prod delta grows
exponentially in the column index and overflows float32 if carried
directly (see Shrinkage.py).

Scope: FIXED truncation level K (an overfitted K is enough -- redundant
columns are shrunk toward zero by the prior, and the paper's Theorem 1
bounds the truncation error).  The adaptive choice of the number of
factors (paper Section 3.2) is NOT implemented; the effective number of
factors is read off the per-entry marginal credible intervals of B (see
mgp.base.BaseMGP.n_factors; this is not the paper's Section 3.2 rule).

JAX-specific notes
------------------
* The modules compute in the process-wide working precision (float32 by
  default, float64 optional; see mgp._precision): X is coerced on entry
  and every module derives its dtype from the mgp._precision constants.
  jax's x64 mode is enabled by the top-level mgp import (required for
  the float64 regime, and left enabled afterwards).
* The Gibbs `seed` determines one JAX key per sweep up front. Keep
  `init_seed` fixed as well for starts that draw loadings with NumPy.
* The chain is executed as jax.lax.scan over the sweep keys, in chunks
  of at most _CHUNK sweeps: each chunk is ONE compiled XLA While loop
  (the full 4-step sweep inside), with no Python dispatch or host
  synchronization inside.  Between chunks the draws are copied to the
  host (bounded device memory, progress reports, finiteness audit).
  Two compiled runners are used: a burn-in runner that advances the
  state without collecting draws, and a collecting runner that returns
  only the KEPT draws of the chunk (the last sweep of every `thin`-sweep
  block; keep-phase chunks are multiples of `thin`, except the final
  remainder).  Thinning therefore costs no extra device memory or host
  traffic, and a device-side finiteness flag preserves the per-sweep
  audit.  Compilation is cached per (chunk length, thin, shapes) across
  GS_MGP calls and is done ahead of time (lower().compile()). The
  sampling_sec timer covers only synchronized runner calls, while
  runtime_sec also includes key slicing, transfers and host checks.
  With graph=True (GPU only),
  the runners are compiled with XLA command buffers, so each chunk is
  additionally recorded as ONE CUDA graph and replayed.
* All Gamma draws are EXACT (jax.random.gamma is a pure XLA primitive,
  capturable by CUDA graphs on every backend); no chi-square
  approximation is offered -- exact Gamma needs no accuracy-for-speed
  tradeoff here (see Shrinkage.py).
* Posterior draws are stored on the host and returned as numpy arrays.

Implementation: JAX-based, functional style.
"""

import os
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from ._diagnostics import Report, Stage
from .B_sample import B_sample, _draw_loadings_checked
from .eta_sample import eta_sample, _draw_scores_checked
from .Shrinkage import phi_sample, prior_scales, shrinkage
from .Sigma2_sample import sigma2_sample

__all__ = ["GS_MGP"]

_F64 = jnp.float64  # working precision of the whole package (x64 enabled at import)

# Sweeps per lax.scan chunk (shrunk adaptively for large p*K, see
# _chunk_sizes / _keep_chunk_sizes): gives one progress report and one
# finiteness audit per chunk.
_CHUNK = 500
# Cap on device-side collected draws per chunk, in bytes (the burn runner
# collects nothing; the keep runner collects ceil(chunk / thin) states).
_CHUNK_BYTES = 256 * 2 ** 20


def _sweep(state, key, X, nu, a1, a2, a_sigma, b_sigma, *, report=None, sweep=None):
    """One MATLAB-ordered Gibbs sweep (paper steps 3 -> 1 -> 4 -> 5 -> 2).

    Scalar hyperparameters are traced, so changing them does not
    trigger recompilation.  This stays UN-jitted: it is compiled inline
    into the scan runners below.
    """
    B, sigma2, phi, log_delta = state
    k_eta, k_sh, k_s2, k_B = jax.random.split(key, 4)
    if report is None:
        eta = eta_sample(k_eta, X, B, sigma2)
    else:
        eta, info = _draw_scores_checked(k_eta, X, B, sigma2)
        report = report.draw(sweep, Stage.SCORE, info)
    # The loading draw uses the shrinkage and residual variance entering this sweep.
    D = prior_scales(phi, log_delta)
    if report is None:
        B = B_sample(k_B, X, D, eta, sigma2)
    else:
        def loading():
            draw, info = _draw_loadings_checked(k_B, X, D, eta, sigma2)
            return draw, report.draw(sweep, Stage.LOADING, info)

        B, report = jax.lax.cond(report.failed, lambda: (B, report), loading)

    def finish():
        _, local, delta = shrinkage(k_sh, B, phi, log_delta, a1, a2, nu)
        noise = sigma2_sample(k_s2, X, B, eta, a_sigma, b_sigma)
        if report is not None:
            checked = report.check(sweep, Stage.PHI, local)
            checked = checked.check(sweep, Stage.LOG_DELTA, delta)
            checked = checked.check(sweep, Stage.SIGMA2, noise)
            candidate = (B, noise, local, delta)
            return jax.lax.cond(checked.failed, lambda: state, lambda: candidate), checked
        if X.dtype == jnp.float32:
            # A generated variance must be positive. Keep the variance floor
            # for the Gaussian solves separate from chain validity checks.
            valid = jnp.all(jnp.isfinite(local) & (local > 0)) & jnp.all(jnp.isfinite(delta))
            noise = jnp.where(valid & (noise > 0), noise, jnp.nan)
        return (B, noise, local, delta), (B, noise)

    if report is not None:
        return jax.lax.cond(report.failed, lambda: (state, report), finish)
    return finish()


def _diagnose_impl(state, keys, key_extra, X, nu, a1, a2, a_sigma, b_sigma):
    """Replay every sweep without retaining draws or timing diagnostic work."""
    def step(pair, inputs):
        st, report = pair
        sweep, key = inputs

        def advance():
            return _sweep(st, key, X, nu, a1, a2, a_sigma, b_sigma,
                          report=report, sweep=sweep)

        return jax.lax.cond(report.failed, lambda: pair, advance), None

    numbers = jnp.arange(1, len(keys) + 1, dtype=jnp.int32)
    (state, report), _ = jax.lax.scan(step, (state, Report.empty()), (numbers, keys))

    def final_score():
        _, info = _draw_scores_checked(key_extra, X, state[0], state[1])
        return report.draw(len(keys) + 1, Stage.ETA_LAST, info)

    return jax.lax.cond(report.failed, lambda: report, final_score)


def _run_burn_impl(state, keys, X, nu, a1, a2, a_sigma, b_sigma):
    """Advance the chain over a chunk of burn-in keys, collecting
    nothing.  Returns only the final state."""
    def f(state, k):
        state, _ = _sweep(state, k, X, nu, a1, a2, a_sigma, b_sigma)
        return state, None

    state, _ = jax.lax.scan(f, state, keys)
    return state


def _run_keep_impl(state, keys, X, nu, a1, a2, a_sigma, b_sigma, thin):
    """Advance the chain over a keep-phase chunk, collecting only the kept
    sweeps.

    Keep-phase chunks are multiples of `thin` sweeps long (except the final
    remainder, whose trailing sweeps contain no kept draw), and every chunk
    starts on a keep boundary ((post-burn-in sweep index + 1) % thin == 0 is
    the keep rule).  The kept sweeps of a chunk are therefore exactly the
    last sweep of each `thin`-sweep block: only those states leave the
    device, so thinning costs no extra device memory and no extra host
    traffic.  A running finiteness flag preserves the per-sweep audit that
    the old collect-everything runner performed on the collected chunk.
    """

    def step(carry, k):
        st, ok = carry
        st_new, (B, s2) = _sweep(st, k, X, nu, a1, a2, a_sigma, b_sigma)
        ok = ok & jnp.isfinite(B).all() & jnp.isfinite(s2).all()
        return (st_new, ok), None

    def block(carry, kb):
        # One `thin`-sweep block; collect the state of its last (kept) sweep.
        (st, ok), _ = jax.lax.scan(step, carry, kb)
        return (st, ok), (st[0], st[1])

    c = keys.shape[0]
    nblocks = c // thin
    ntail = c - nblocks * thin
    ok = jnp.asarray(True)
    if nblocks:
        keys_b = keys[: nblocks * thin].reshape((nblocks, thin) + keys.shape[1:])
        (state, ok), (Bk, s2k) = jax.lax.scan(block, (state, ok), keys_b)
    else:
        Bk = jnp.zeros((0, state[0].shape[0], state[0].shape[1]),
                       dtype=state[0].dtype)
        s2k = jnp.zeros((0, state[1].shape[0]), dtype=state[1].dtype)
    if ntail:
        (state, ok), _ = jax.lax.scan(
            step, (state, ok), keys[nblocks * thin:]
        )
    return state, (Bk, s2k), ok


# XLA:GPU command-buffer (CUDA graph) capture of the whole scan While
# loop.  Enable capture of the nested shrinkage scans as well as the
# Gaussian solves.  Compiler options are local to each compiled runner.
_GRAPH_COMPILER_OPTIONS = {
    "xla_gpu_enable_command_buffer":
        "FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,CONDITIONAL,WHILE",
    "xla_gpu_graph_min_graph_size": 1,
}

_run_burn = jax.jit(_run_burn_impl)
_run_keep = jax.jit(_run_keep_impl, static_argnames=("thin",))
_run_burn_graph = jax.jit(_run_burn_impl,
                          compiler_options=_GRAPH_COMPILER_OPTIONS)
_run_keep_graph = jax.jit(_run_keep_impl, static_argnames=("thin",),
                          compiler_options=_GRAPH_COMPILER_OPTIONS)
_diagnose = jax.jit(_diagnose_impl)
_diagnose_graph = jax.jit(_diagnose_impl, compiler_options=_GRAPH_COMPILER_OPTIONS)


def _chunk_sizes(total: int, p: int, K: int) -> list[int]:
    """Split `total` sweeps into chunk lengths bounded by _CHUNK and by
    the per-chunk device memory cap _CHUNK_BYTES (the burn-in runner
    collects nothing)."""
    itemsize = 4 if _F64 == jnp.float32 else 8
    per_sweep = (p * K + p) * itemsize
    chunk = max(1, min(_CHUNK, _CHUNK_BYTES // max(per_sweep, 1)))
    sizes, left = [], total
    while left > 0:
        sizes.append(min(chunk, left))
        left -= sizes[-1]
    return sizes


def _keep_chunk_sizes(total: int, p: int, K: int, thin: int) -> list[int]:
    """Split the keep phase into chunk lengths that are multiples of `thin`
    (except a final remainder), so every chunk starts on a keep boundary and
    the collecting runner can return exactly the kept sweeps.

    The device-side buffer per chunk holds ceil(chunk / thin) states, so the
    _CHUNK_BYTES cap applies to the collected draws and `thin` proportionally
    increases the sweeps per chunk.  The final chunk may be shorter; its
    trailing sweeps contain no kept draw, so it needs no alignment.
    """
    itemsize = 4 if _F64 == jnp.float32 else 8
    per_kept = (p * K + p) * itemsize
    cap_kept = max(1, _CHUNK_BYTES // max(per_kept, 1))
    raw = min(_CHUNK, cap_kept * thin)
    step = max(thin, (raw // thin) * thin)
    sizes, left = [], total
    while left > 0:
        sizes.append(min(step, left))
        left -= sizes[-1]
    return sizes


def _audit_host(arrs: tuple[np.ndarray, ...], upto: int,
                device_ok: bool = True) -> None:
    """Finiteness audit of one host-side chunk.

    `device_ok` carries the device-side per-sweep finiteness flag of the
    collecting runner (it audits every sweep, not just the kept draws).
    A failed FP32 Gaussian draw sets the entire array to NaN. The next
    conditional rejects non-finite inputs, so this persists through burn-in.
    """
    if not bool(device_ok) or not all(np.isfinite(a).all() for a in arrs):
        raise FloatingPointError(
            f"non-finite state (B or sigma2) detected in the "
            f"chunk ending at sweep {upto}. Discard this chain. For FP32, "
            "rerun with the same seeds and diagnostic=True in GS_MGP to locate "
            "the first failure."
        )


def _matched_initial_state(phi_key, B0, noise, n, nu):
    """Match column precisions to loading energies for a common noise variance."""
    p = B0.shape[0]
    # 1/tau_h = ||B0[:, h]||^2 / p + v/n. Compute its square root
    # in host float64 without squaring large loadings. Even an all-zero
    # column has finite precision n/v. The sampler carries log increments.
    rms = np.hypot.reduce(B0, axis=0, dtype=np.float64) / np.sqrt(p)
    log_tau = -2.0 * np.log(np.hypot(rms, np.sqrt(float(noise[0]) / n)))
    log_delta = jnp.asarray(np.diff(log_tau, prepend=0.0), dtype=_F64)
    B = jnp.asarray(B0, dtype=_F64)
    sigma2 = jnp.asarray(noise, dtype=_F64)
    # Use the same cumulative precision that prior_scales will reconstruct.
    phi = phi_sample(phi_key, B, jnp.cumsum(log_delta), nu)
    valid = jnp.all(jnp.isfinite(log_delta)) & jnp.all(jnp.isfinite(phi) & (phi > 0))
    if not bool(valid):
        raise FloatingPointError("invalid initial shrinkage state; check data and nu")
    return B, sigma2, phi, log_delta


def _ppca_initial_state(phi_key, X, K, nu):
    """Seed the chain from PPCA and draw phi conditional on B and tau."""
    from .._spectral import ppca_seeds

    B0, noise, _, _, info = ppca_seeds(X, K, dtype=np.dtype(_F64))
    return _matched_initial_state(phi_key, B0, noise, X.shape[0], nu), info


def _standard_normal_initial_state(phi_key, X, K, nu, init_seed):
    """Start with iid N(0, 1) loadings and unit residual variances."""
    if (isinstance(init_seed, (bool, np.bool_))
            or not isinstance(init_seed, (int, np.integer)) or init_seed < 0):
        raise ValueError("init_seed must be a nonnegative integer")
    n, p = X.shape
    if n < 1 or p < 1:
        raise ValueError("standard_normal requires nonempty data")
    dtype = np.dtype(_F64)
    # Draw in NumPy float64 before rounding, matching the simulation benchmarks.
    B0 = np.random.default_rng(init_seed).standard_normal((p, K)).astype(dtype, copy=False)
    noise = np.ones(p, dtype=dtype)
    info = dict(method="standard_normal", init_seed=int(init_seed),
                precision=dtype.name, noise_variance=1.0)
    return _matched_initial_state(phi_key, B0, noise, n, nu), info


def GS_MGP(
    X: jax.Array,
    K: int,
    nu: float = 3.0,
    a1: float = 2.1,
    a2: float = 3.1,
    a_sigma: float = 1.0,
    b_sigma: float = 0.3,
    n_iter: int = 10000,
    burn_in: int = 5000,
    thin: int = 10,
    seed: int | None = None,
    verbose: bool = True,
    graph: bool = False,
    init_method: str = "prior",
    init_seed: int = 2026,
    *,
    diagnostic: bool = False,
) -> dict:
    r"""Gibbs sampler for the Bayesian factor model with the MGP
    shrinkage prior (Bhattacharya & Dunson, 2011, Section 3.1, fixed
    truncation).

    Runs n_iter sweeps on the truncated model with K columns.  Each
    sweep updates, in order (all exact full conditionals; cf. the
    paper's Section 3.1):

        1. eta    ~ pi(eta | B, sigma2, X)              [eta_sample]
        2. B      ~ pi(B | eta, sigma2, phi, tau, X)    [B_sample]
        3. phi    ~ pi(phi | B, tau)                    [Shrinkage step 4]
           delta_h ~ pi(delta_h | B, phi, delta_{-h})    [step 5, h = 1..K]
        4. sigma2 ~ pi(sigma2 | B, eta, X)              [sigma2_sample]

    Parameters
    ----------
    X : array-like, shape (n, p)
        Input data matrix, used as supplied and coerced to the working
        precision (float32 by default).  No additional centering or scaling
        is applied, matching ``GibbsMGP(center=False, standardize=False)``;
        use the estimator wrapper when preprocessing is required.
    K : int
        Truncation level of the loading matrix (number of columns);
        must be an integer >= 1 (integral floats are coerced).  An
        overfitted K is enough: redundant columns are shrunk toward
        zero by the increasing shrinkage of the MGP prior.
    nu : float
        Degrees of freedom of the local shrinkage prior
        phi_jh ~ Ga(nu/2, nu/2).  Paper default nu = 3; the paper's
        theory (Theorem 1) assumes nu > 2, and 0 < nu <= 2 triggers a
        RuntimeWarning (the sampler remains valid).
    a1, a2 : float
        FIXED shape hyperparameters of the column shrinkage priors,
        delta_1 ~ Ga(a1, 1), delta_l ~ Ga(a2, 1); both > 0.  The paper
        (Section 4.1) instead places Ga(2, 1) hyperpriors on them and
        updates them by Metropolis-Hastings (their Step 6) -- omitted
        here by design (see the module docstring).  The defaults 2.1/3.1
        follow Durante (2017), matching :class:`mgp.GibbsMGP`.  The tau_h are stochastically
        increasing under a2 > 1 (a RuntimeWarning fires otherwise) and
        the paper's Theorem 1 truncation bound additionally wants
        a2 > 2.
    a_sigma, b_sigma : float
        Hyperparameters of the gamma prior on the idiosyncratic
        PRECISION, sigma_j^{-2} ~ Ga(a_sigma, b_sigma); both > 0.
        Implementation default: a_sigma = 1, b_sigma = 0.3, matching the
        paper's Section 4.1 calibration.
    n_iter, burn_in, thin : int
        Total sweeps, discarded initial sweeps, and keep-every-thin.
        Defaults are 10000, 5000 and 10, retaining 500 draws.
    seed : int or None
        Seed for jax.random.PRNGKey.  None draws a random seed.  The
        same seed (on the same backend) reproduces the same chain,
        including eta_last / D_last.
    verbose : bool
        Print progress about every 10% of the sweeps (reports are
        emitted at chunk boundaries, so small runs print less often).
    graph : bool
        If True and the backend is GPU, compile the scan runners with
        XLA command buffers (CUDA graphs): the whole chunk -- all its
        sweeps, RNG included -- is recorded as one CUDA graph on first
        execution and replayed afterwards.  The math is unchanged and a
        fixed seed still reproduces the chain.  Requires a GPU backend;
        on CPU/TPU a RuntimeWarning is issued and the run proceeds with
        the plain runners.
    init_method : {"prior", "spectral_varimax", "ppca", "standard_normal"}, default "prior"
        The prior start sets all loadings to zero and independently draws
        residual precisions, local precisions and column multipliers from
        their configured priors using ``seed``.  The spectral start
        rotates and orders thin-SVD loadings and uses a residual variance
        seed per variable. The PPCA start requires numerical rank >= 2.
        It uses principal-axis loadings B and a common noise variance v.
        The standard normal start uses iid N(0, 1) loadings and v = 1.
        Both set tau_h = 1 / (mean_j B_jh^2 + v/n) and use ``seed`` to
        draw phi conditional on B and tau before the first sweep.
    init_seed : nonnegative int, default 2026
        NumPy seed for all standard normal loadings, or for spectral
        columns beyond the numerical rank. Ignored by prior and PPCA.
    diagnostic : bool, default False
        Run a separate FP32 diagnostic scan using the same seed schedule.
        Return only seed, first_risk, first_failure, score_qr_count,
        loading_qr_count (batches), and eta_last_qr. Events use one-based
        sweeps and zero-based rows (-1 for shared systems). The extra
        score draw is numbered n_iter + 1 and counted separately.

    Returns
    -------
    dict with keys
        "B"       : (S, p, K) kept loading matrices on the host in the
                    working precision, S = (n_iter - burn_in) // thin;
        "sigma2"  : (S, p) kept variance vectors, likewise;
        "eta_last": (K, n) latent factors drawn from the FINAL state
                    (one extra partial sweep; for diagnostics or warm
                    starts);
        "D_last"  : (p, K) prior scales 1/sqrt(phi tau) of the final
                    state (deterministic in the final shrinkage state);
        "seed"    : the seed actually used;
        "initialization_method", "initialization_info" : selected
                    starting method and its diagnostics;
        "initialization_sec" : chain initialization and sweep key setup;
        "compile_sec" : ahead-of-time compilation of scan runners;
        "sampling_sec" : synchronized burn-in and sampling kernels;
        "runtime_sec" : wall-clock seconds of the scan loop, including
                    key slicing, sample transfers and host checks.

    Initialization: the default prior start sets every loading to zero
    and draws the shrinkage and noise precisions from their priors.  The
    optional spectral-varimax start uses sorted, rotated thin-SVD
    loadings and per-variable residual noise, and sets phi to 1 and log
    delta to log(a1, a2, ..., a2).
    Memory note: the B chain costs S*p*K*itemsize(working dtype) bytes on
    the host -- use thinning for very large p.
    """
    if diagnostic and _F64 != jnp.float32:
        raise ValueError("Gaussian diagnostics require float32 sampling")
    if not isinstance(init_method, str) or init_method not in (
        "spectral_varimax", "prior", "ppca", "standard_normal",
    ):
        raise ValueError(
            "init_method must be 'prior', 'spectral_varimax', 'ppca' or 'standard_normal'"
        )
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    key = jax.random.PRNGKey(seed)

    # working precision throughout: every module derives its dtype from
    # the shared _F64 constant (flipped by mgp._precision.set_precision)
    X = jnp.asarray(X, dtype=_F64)
    if not bool(np.isfinite(np.asarray(X)).all()):
        raise ValueError(
            "X must contain only finite values (found NaN or inf); note that "
            "finite float64 inputs can overflow to inf in float32 working "
            "precision"
        )

    # ---- hyperparameter validation ----------------------------------------
    # integral floats (K = 10.0) are coerced; a fractional K would be
    # silently truncated by the jnp.arange below (K = 2.5 -> 3 columns)
    if K != int(K) or K < 1:
        raise ValueError(f"K must be an integer >= 1, got {K}")
    K = int(K)
    for _name, _val in (("n_iter", n_iter), ("burn_in", burn_in), ("thin", thin)):
        if isinstance(_val, bool) or not isinstance(_val, (int, np.integer)):
            raise ValueError(f"{_name} must be an integer, got {_val!r}")
    n_iter, burn_in, thin = int(n_iter), int(burn_in), int(thin)
    for name, val in (("nu", nu), ("a1", a1), ("a2", a2),
                      ("a_sigma", a_sigma), ("b_sigma", b_sigma)):
        if not val > 0:  # also rejects NaN
            raise ValueError(f"{name} must be > 0, got {name} = {val}")
    if nu <= 2:
        warnings.warn(
            f"nu = {nu} violates the condition nu > 2 used by the "
            "paper's theory (Theorem 1 is stated for nu = 3 and any "
            "nu > 2): the asymptotic truncation bound need not apply, "
            "although the sampler on the K-truncated model remains "
            "valid",
            RuntimeWarning,
        )
    if a2 <= 1:
        warnings.warn(
            f"a2 = {a2} violates the condition a2 > 1 under which the "
            "tau_h are stochastically increasing (paper Section 2.1); "
            "the increasing shrinkage that suppresses redundant columns "
            "is lost, although the sampler remains valid",
            RuntimeWarning,
        )

    if not 0 <= burn_in < n_iter:
        raise ValueError(f"need 0 <= burn_in < n_iter, got {burn_in}/{n_iter}")
    if thin < 1:
        raise ValueError(f"thin must be >= 1, got {thin}")
    if (n_iter - burn_in) // thin == 0:
        raise ValueError(
            f"no draws would be kept: (n_iter - burn_in) // thin = "
            f"({n_iter} - {burn_in}) // {thin} = 0; reduce thin or burn_in"
        )

    n, p = X.shape

    # ---- initialize ---------------------------------------------------------
    t_init = time.perf_counter()
    delta_shapes = jnp.full((K,), a2, dtype=_F64).at[0].set(a1)
    if init_method == "prior":
        init_key, key = jax.random.split(key)
        noise_key, phi_key, delta_key = jax.random.split(init_key, 3)
        B = jnp.zeros((p, K), dtype=_F64)
        # A unit-rate Gamma draw g gives precision g / b_sigma.
        # Work in logs so that scaling takes place before exponentiation.
        log_g = jax.random.loggamma(noise_key, a_sigma, shape=(p,), dtype=_F64)
        sigma2 = jnp.exp(jnp.log(jnp.asarray(b_sigma, dtype=_F64)) - log_g)
        half_nu = jnp.asarray(nu / 2, dtype=_F64)
        log_g = jax.random.loggamma(phi_key, half_nu, shape=(p, K), dtype=_F64)
        phi = jnp.exp(log_g - jnp.log(half_nu))
        log_delta = jax.random.loggamma(delta_key, delta_shapes, dtype=_F64)
        valid = (
            jnp.all(jnp.isfinite(sigma2) & (sigma2 > 0))
            & jnp.all(jnp.isfinite(phi) & (phi > 0))
            & jnp.all(jnp.isfinite(log_delta))
        )
        if not bool(valid):
            raise FloatingPointError(
                f"prior initialization produced values outside the range of {X.dtype}; "
                "check the prior parameters or use a wider working precision"
            )
        initialization_info = {"method": init_method, "initial_rank": 0}
    elif init_method == "ppca":
        phi_key, key = jax.random.split(key)
        (B, sigma2, phi, log_delta), initialization_info = _ppca_initial_state(
            phi_key, X, K, nu,
        )
    elif init_method == "standard_normal":
        phi_key, key = jax.random.split(key)
        (B, sigma2, phi, log_delta), initialization_info = _standard_normal_initial_state(
            phi_key, X, K, nu, init_seed,
        )
    else:
        from .._spectral import spectral_seeds

        dtype = np.dtype(np.float32 if _F64 == jnp.float32 else np.float64)
        B_seed, noise_seed, _, _, initialization_info = spectral_seeds(
            X, K, seed=init_seed, dtype=dtype, varimax=True,
        )
        B = jnp.asarray(B_seed, dtype=_F64)
        sigma2 = jnp.asarray(noise_seed, dtype=_F64)
        phi = jnp.ones((p, K), dtype=_F64)
        log_delta = jnp.log(delta_shapes)

    n_keep = (n_iter - burn_in) // thin

    state0 = (B, sigma2, phi, log_delta)
    args = jax.device_put((X, nu, a1, a2, a_sigma, b_sigma))

    # one key per sweep, split up front: same seed -> same chain.  An
    # (n_iter + 1)-th child is reserved for the eta_last partial sweep
    # at the end of the run; children of one split are distinct by
    # construction, so it never collides with an in-chain sweep key.
    keys_all = jax.random.split(key, n_iter + 1)
    keys, key_extra = keys_all[:n_iter], keys_all[n_iter]
    jax.block_until_ready((state0, args, keys, key_extra))
    initialization_sec = time.perf_counter() - t_init

    # ---- runner selection (graph mode = XLA command buffers on GPU) ---------
    use_graph = graph and jax.default_backend() == "gpu"
    if graph and not use_graph:
        warnings.warn(
            f"graph=True requires a GPU backend (got "
            f"'{jax.default_backend()}'); running with the plain runners",
            RuntimeWarning,
        )
    if diagnostic:
        diagnose = _diagnose_graph if use_graph else _diagnose
        report = jax.device_get(diagnose(state0, keys, key_extra, *args))
        return dict(seed=seed, **report.as_dict())
    run_burn = _run_burn_graph if use_graph else _run_burn
    run_keep = _run_keep_graph if use_graph else _run_keep

    # Compile each distinct chunk length once and call the executables
    # directly. The static thin argument is bound during lowering.
    burn_sizes = _chunk_sizes(burn_in, p, K)
    keep_sizes = _keep_chunk_sizes(n_iter - burn_in, p, K, thin)
    key_specs = {c: jax.ShapeDtypeStruct((c, *keys.shape[1:]), keys.dtype)
                 for c in set(burn_sizes + keep_sizes)}
    t_compile = time.perf_counter()
    burn_exec = {c: run_burn.lower(state0, key_specs[c], *args).compile()
                 for c in set(burn_sizes)}
    keep_exec = {c: run_keep.lower(state0, key_specs[c], *args, thin=thin).compile()
                 for c in set(keep_sizes)}
    compile_sec = time.perf_counter() - t_compile

    # ---- run ------------------------------------------------------------------
    state = state0
    host_dtype = np.float32 if _F64 == jnp.float32 else np.float64
    B_keep = np.empty((n_keep, p, K), dtype=host_dtype)   # stored on host
    s2_keep = np.empty((n_keep, p), dtype=host_dtype)

    t_start = time.perf_counter()
    sampling_sec = 0.0
    report = max(1, n_iter // 10)
    last_report = 0

    # burn-in: advance without collecting (audit the carried state per chunk)
    start = 0
    for c in burn_sizes:
        chunk_keys = jax.block_until_ready(keys[start:start + c])
        t_chunk = time.perf_counter()
        state = jax.block_until_ready(burn_exec[c](state, chunk_keys, *args))
        sampling_sec += time.perf_counter() - t_chunk
        start += c
        _audit_host((np.asarray(state[0]), np.asarray(state[1])), start)
        if verbose and (start - last_report >= report or start == n_iter):
            print(f"GS_MGP: sweep {start}/{n_iter}", flush=True)
            last_report = start

    # kept phase: the collecting runner returns only the kept draws of each
    # chunk (the last sweep of every `thin`-sweep block), so thinning costs
    # no extra device memory or host traffic.
    kept = 0
    for c in keep_sizes:
        chunk_keys = jax.block_until_ready(keys[start:start + c])
        t_chunk = time.perf_counter()
        state, (Bc, s2c), chunk_ok = jax.block_until_ready(
            keep_exec[c](state, chunk_keys, *args)
        )
        sampling_sec += time.perf_counter() - t_chunk
        Bc, s2c = np.asarray(Bc), np.asarray(s2c)
        _audit_host((Bc, s2c), start + c, device_ok=chunk_ok)
        take = Bc.shape[0]
        B_keep[kept:kept + take] = Bc
        s2_keep[kept:kept + take] = s2c
        kept += take
        start += c
        if verbose and (start - last_report >= report or start == n_iter):
            print(f"GS_MGP: sweep {start}/{n_iter}", flush=True)
            last_report = start

    runtime = time.perf_counter() - t_start
    if kept != n_keep:
        raise RuntimeError(
            f"kept {kept} draws but expected {n_keep}: the thinning "
            "bookkeeping is inconsistent -- please report this bug"
        )

    # eta_last / D_last: one extra partial draw from the final state
    # (eta from its exact conditional; D is deterministic in the final
    # shrinkage state).  key_extra is the reserved (n_iter + 1)-th child
    # of the up-front split, so the final eta draw uses a fresh key.
    eta_last = np.asarray(eta_sample(key_extra, X, state[0], state[1]))
    D_last = np.asarray(prior_scales(state[2], state[3]))
    if _F64 == jnp.float32:
        if not np.isfinite(eta_last).all():
            raise FloatingPointError("Non-finite eta_last in the final conditional score draw")
        if not np.isfinite(D_last).all():
            raise FloatingPointError("Non-finite D_last in the final shrinkage state")

    return {
        "B": B_keep,
        "sigma2": s2_keep,
        "eta_last": eta_last,
        "D_last": D_last,
        "seed": seed,
        "initialization_method": init_method,
        "initialization_info": initialization_info,
        "initialization_sec": initialization_sec,
        "compile_sec": compile_sec,
        "sampling_sec": sampling_sec,
        "runtime_sec": runtime,
    }
