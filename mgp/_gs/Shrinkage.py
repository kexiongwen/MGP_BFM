"""
Shrinkage.py  (JAX, working precision)

Shrinkage-parameter steps of the Gibbs sampler for the multiplicative
gamma process (MGP) prior of Bhattacharya & Dunson (2011), "Sparse
Bayesian infinite factor models", Biometrika 98, 291-306.  Steps 4-5 of
Section 3.1; the prior is their eq. (3):

    lambda_jh | phi_jh, tau_h ~ N(0, (phi_jh tau_h)^{-1}),
    phi_jh ~ Ga(nu/2, nu/2),
    tau_h = prod_{l<=h} delta_l,
    delta_1 ~ Ga(a1, 1),   delta_l ~ Ga(a2, 1)  (l >= 2),

with nu and (a1, a2) FIXED hyperparameters given as inputs (the paper's
Step 6 updates a1, a2 by Metropolis-Hastings under Ga(2, 1)
hyperpriors -- deliberately not implemented here: the exact
conditionals pi(a1, a2 | delta) are proper, but at large p and
overfitted K their normalizing constants (Gamma-function products
raised to K-1) overflow floating point -- for p ~ 1000, K = 50 they are
of order 10^7105 -- so the MH chain would be numerically degenerate;
fixing (a1, a2) is a deliberate simplification).

Given the current loading matrix B (= Lambda), this module draws, in the
paper's order,

    Step 4:  phi_jh | B, tau_h ~ Ga( (nu + 1)/2, (nu + tau_h B_jh^2) / 2 ),
                                              (independent over j, h)
    Step 5:  delta_1 | B, phi, delta_2..K ~ Ga( a1 + pK/2,
                                     1 + (1/2) sum_{l=1}^{K} tau_l^{(1)} S_l ),
             delta_h | B, phi, delta_{-h} ~ Ga( a2 + p(K - h + 1)/2,
                                     1 + (1/2) sum_{l=h}^{K} tau_l^{(h)} S_l ),
                                       (h >= 2; SEQUENTIAL over h: each
                                        delta_h is drawn from its full
                                        conditional given the LATEST
                                        delta_{-h} -- delta_1..delta_{h-1}
                                        already refreshed this sweep)
             with S_l = sum_{j=1}^{p} phi_jl B_jl^2  and
             tau_l^{(h)} = tau_l / delta_h = prod_{t <= l, t != h} delta_t,

The Step-5 scan is Gauss-Seidel.  The conditional rates depend on
previous draws in the same sweep.  Only the independent unit-rate
Gamma variates can be drawn in a batch.  Two linear scans combine
the old suffixes with the refreshed prefixes to compute the rates.

The shrinkage block also returns the prior standard deviations

    D_jh = 1 / sqrt(phi_jh tau_h)

that B's Gaussian full conditional consumes (see B_sample.py).  Because
the phi-conditional depends on tau = tau(delta) and the delta-conditional
depends on phi, BOTH (phi, log delta) are carried as sampler state
between sweeps -- unlike shrinkage priors whose block admits a one-shot
marginal-then-conditional regeneration each sweep.

Numerical design (the heart of this module)
-------------------------------------------
tau_h = prod_{l<=h} delta_l is a cumulative PRODUCT that legitimately
spans hundreds of log-units: E[log delta_l] = psi(a2) > 0 for a2 >~ 1.5
(paper default regime a2 ~ 2-3), so log tau_h grows linearly in h and a
direct float32 cumprod over/underflows to inf/0 once h is moderate.
Both directions poison the chain downstream:

    tau = inf  ->  delta-rate inf  ->  delta ~ 0  ->  tau = 0
               ->  D = 1/sqrt(phi * 0) = inf     ->  NaN in B_sample;

so tau is NEVER materialized standalone.  The canonical state is
log delta (a K-vector); every quantity below is assembled in log space:

* log tau = cumsum(log delta) avoids forming a product of increments.
* Squaring a tiny loading can underflow even when tau_l S_l is moderate.
  We compute log S_l = logsumexp_j(log phi_jl + 2 log|B_jl|).
  A zero column gives log S_l = -inf and contributes zero to every rate.
  The reverse scan combines S_l terms with logaddexp.  The forward scan
  adds the log of the updated prefix product and caps log rate_h at 80
  before exponentiating.
* The phi-rate term tau_h B_jh^2 is assembled as
  exp( log tau_h + 2 log|B_jh| ) with the same exponent cap: the true
  product is O(1/phi_jh), and the cap only fires when the resulting phi
  would underflow to ~0 in float32 anyway.
* The prior scales D = exp( -(log phi + log tau)/2 ) are capped ABOVE at
  exp(34.5) ~ 9.6e14: the whitened system of B_sample forms w*w' products,
  and |w| beyond ~1e15 overflows the float32 ceiling (the same bound as
  the adversarial tests of this implementation); the cap binds only when
  tau_h is so
  small that the prior is effectively flat (an unconstrained column),
  never in the shrinking direction.  On the lower side exp() underflows
  to 0, which decouples the coordinate exactly in the w -> 0 limit
  (B_jh = w_jh gamma_jh -> 0).
* delta draws are floored at the smallest positive normal float32 before
  the log, and phi draws likewise, so the carried state never contains
  exact zeros (which would make log(0) = -inf propagate).

No chi-square Gamma approximation is used anywhere in this module:
exact jax.random.gamma is a
pure XLA primitive -- exact, capturable, and fast on every backend --
so no accuracy-for-speed tradeoff is needed for the MGP shrinkage steps.

JAX-specific notes
------------------
* Working precision (float32 by default; float64 optional via
  mgp._precision) throughout; every public function takes an explicit
  jax.random.PRNGKey as its first argument (the deterministic
  prior_scales takes none).  The design comments below reference the
  float32 magnitudes the machinery was originally designed for -- the
  guards remain active and correct in either precision.
* Scalars (a1, a2, nu) are traced, so changing them does not
  trigger recompilation.
"""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["phi_sample", "delta_sample", "prior_scales", "shrinkage"]

_F64 = jnp.float64  # package working precision (x64 enabled at import)
_LN2 = 0.6931471805599453
# exponent caps: rate <= exp(80) ~ 5.5e34 (delta step, phi step) and
# prior scale D <= exp(34.5) ~ 9.6e14 (w*w' products in B_sample stay
# below the float32 ceiling).  See module docstring.
_LOG_CAP_RATE = 80.0
_LOG_CAP_SCALE = 34.5


def _tiny():
    """Smallest positive normal of the CURRENT working precision.

    Computed at trace time (never cached at import): a materialized
    np.float64 scalar is strongly typed and would silently promote
    float32 traces to float64 under x64 (the regime set by
    mgp._precision.set_precision after import).
    """
    return jnp.finfo(_F64).tiny


def phi_sample(
    key: jax.Array,
    B: jax.Array,
    log_tau: jax.Array,
    nu: float,
) -> jax.Array:
    r"""Step 4: one exact draw of the local shrinkage parameters phi.

    phi_jh | B, tau ~ Ga((nu + 1)/2, (nu + tau_h B_jh^2) / 2),
    independent over (j, h) and from the current B.

    The rate term tau_h B_jh^2 is assembled in log space as
    exp(log tau_h + 2 log|B_jh|) with the exponent capped at
    _LOG_CAP_RATE: the true product is O(1/phi_jh) (chi-square-like),
    and the cap only fires when the draw would underflow to ~0 in
    float32 anyway (statistically invisible; see module docstring).

    Parameters
    ----------
    key : jax.random.PRNGKey
    B : array-like, shape (p, K)
        Factor loading matrix at the current iteration.
    log_tau : array-like, shape (K,)
        log of the column shrinkage weights tau_h = prod_{l<=h} delta_l
        (the canonical carrier of the delta state; never pass tau
        itself).
    nu : float
        Degrees of freedom of the local-shrinkage prior
        phi_jh ~ Ga(nu/2, nu/2); paper default nu = 3.

    Returns
    -------
    jnp.ndarray, shape (p, K), working dtype
        The drawn phi, floored at the smallest positive normal of the
        working precision (so the carried state never contains exact zeros).
    """
    B = jnp.asarray(B, dtype=_F64)
    log_tau = jnp.asarray(log_tau, dtype=_F64)

    # x_jh = tau_h B_jh^2 via log space, exponent capped
    log_x = log_tau[None, :] + 2.0 * jnp.log(jnp.maximum(jnp.abs(B), _tiny()))
    x = jnp.exp(jnp.minimum(log_x, _LOG_CAP_RATE))
    rate = 0.5 * (nu + x)

    phi = jax.random.gamma(key, 0.5 * (nu + 1.0), shape=B.shape,
                           dtype=_F64) / rate
    return jnp.maximum(phi, _tiny())


def delta_sample(
    key: jax.Array,
    B: jax.Array,
    phi: jax.Array,
    log_delta: jax.Array,
    a1: float,
    a2: float,
) -> jax.Array:
    r"""Step 5: sequential Gibbs scan over the column shrinkage increments.

    Draws delta_1, ..., delta_K in column order, each from its Gamma
    full conditional given B, phi and the OTHER increments at their
    LATEST values (delta_1..delta_{h-1} already refreshed this sweep):

        delta_1 | ... ~ Ga( a1 + pK/2,
                            1 + (1/2) sum_{l=1}^{K} tau_l^{(1)} S_l ),
        delta_h | ... ~ Ga( a2 + p(K - h + 1)/2,
                            1 + (1/2) sum_{l=h}^{K} tau_l^{(h)} S_l ),  h >= 2,

    with S_l = sum_j phi_jl B_jl^2 and tau_l^{(h)} = prod_{t<=l, t!=h} delta_t.
    At column h this product uses new increments to the left and old
    increments to the right.  In one-based notation,

        R_K = S_K,  R_h = S_h + delta_{h+1,old} R_{h+1},
        P_0 = 1,    P_h = P_{h-1} delta_{h,new}.

    Thus sum_{l>=h} tau_l^{(h)} S_l = P_{h-1} R_h.  A reverse scan
    computes all R_h before any update.  A forward scan divides each
    independent unit-rate Gamma variate by 1 + P_{h-1} R_h / 2 and
    immediately updates P_h.  Both scans use log space and take O(K)
    work after the O(p K) column reduction.

    Parameters
    ----------
    key : jax.random.PRNGKey
    B : array-like, shape (p, K)
        Factor loading matrix at the current iteration.
    phi : array-like, shape (p, K)
        Local shrinkage parameters (the output of phi_sample in the
        same sweep; the paper's cycle draws phi before delta).
    log_delta : array-like, shape (K,)
        Log increments entering this sweep, used for the old suffixes.
    a1, a2 : float
        Shape hyperparameters of the delta priors
        delta_1 ~ Ga(a1, 1), delta_l ~ Ga(a2, 1).

    Returns
    -------
    jnp.ndarray, shape (K,), working dtype
        The log of the DRAWN delta (floored at the smallest positive
        normal of the working dtype before the log), to be carried as
        state and fed to the next phi_sample / delta_sample call.
    """
    B = jnp.asarray(B, dtype=_F64)
    phi = jnp.asarray(phi, dtype=_F64)
    log_delta = jnp.asarray(log_delta, dtype=_F64)
    p, K = B.shape

    # A zero column contributes log S_l = -inf, including in a zero suffix.
    log_S = logsumexp(jnp.log(phi) + 2.0 * jnp.log(jnp.abs(B)), axis=0)

    def suffix(log_tail, inputs):
        log_s, log_old = inputs
        log_r = jnp.logaddexp(log_s, log_tail)
        # Include old delta_h only in the carry for the column to its left.
        return log_old + log_r, log_r

    _, log_R = jax.lax.scan(
        suffix, jnp.asarray(-jnp.inf, dtype=_F64), (log_S, log_delta), reverse=True
    )

    shapes = jnp.full((K,), a2, dtype=_F64).at[0].set(a1)
    shapes += (0.5 * p) * jnp.arange(K, 0, -1, dtype=_F64)
    gamma = jax.random.gamma(key, shapes, dtype=_F64)

    def update(log_prefix, inputs):
        log_r, g = inputs
        log_rate = jnp.logaddexp(0.0, log_prefix + log_r - _LN2)
        rate = jnp.exp(jnp.minimum(log_rate, _LOG_CAP_RATE))
        log_new = jnp.log(jnp.maximum(g / rate, _tiny()))
        return log_prefix + log_new, log_new

    _, log_new = jax.lax.scan(update, jnp.asarray(0.0, dtype=_F64), (log_R, gamma))
    return log_new


def prior_scales(
    phi: jax.Array,
    log_delta: jax.Array,
) -> jax.Array:
    r"""Deterministic map (phi, log delta) -> prior standard deviations.

    D_jh = 1 / sqrt(phi_jh tau_h),  tau_h = prod_{l<=h} delta_l,

    assembled as exp( -(log phi + log tau)/2 ) with log D capped at
    _LOG_CAP_SCALE: B_sample's whitened system forms w*w' products, and
    |w| beyond ~1e15 overflows the float32 ceiling; the cap binds only
    when tau_h is so small that the prior on that column is effectively
    flat, never in the shrinking direction.  On the lower side exp()
    underflows to 0, decoupling the coordinate exactly in the
    w -> 0 limit.

    Parameters
    ----------
    phi : array-like, shape (p, K)
        Local shrinkage parameters (floored at the dtype's tiny).
    log_delta : array-like, shape (K,)
        log of the current delta state.

    Returns
    -------
    jnp.ndarray, shape (p, K), working dtype
        D_jh = prior standard deviation of B_jh, the exact input
        convention of B_sample.py.
    """
    phi = jnp.asarray(phi, dtype=_F64)
    log_delta = jnp.asarray(log_delta, dtype=_F64)

    log_tau = jnp.cumsum(log_delta)
    log_D = -0.5 * (jnp.log(phi) + log_tau[None, :])
    return jnp.exp(jnp.minimum(log_D, _LOG_CAP_SCALE))


def shrinkage(
    key: jax.Array,
    B: jax.Array,
    phi: jax.Array,
    log_delta: jax.Array,
    a1: float,
    a2: float,
    nu: float = 3.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Steps 4-5 in one call: phi -> delta -> prior scales.

    Parameters
    ----------
    key : jax.random.PRNGKey
    B : array-like, shape (p, K)
        Factor loading matrix at the current iteration.
    phi : array-like, shape (p, K)
        Ignored (kept for API compatibility): the returned phi is drawn
        from its exact full conditional given B and the CURRENT tau.
        GS_MGP uses the incoming phi in the loading update before calling
        this function and carries the returned phi into the next sweep.
    log_delta : array-like, shape (K,)
        CURRENT log delta state (carried between sweeps).
    a1, a2 : float
        FIXED shape hyperparameters of the delta priors,
        delta_1 ~ Ga(a1, 1), delta_l ~ Ga(a2, 1) (inputs; the paper's
        Step 6 MH update of (a1, a2) is deliberately omitted, see the
        module docstring).
    nu : float
        Degrees of freedom of phi_jh ~ Ga(nu/2, nu/2); paper default 3.

    Returns
    -------
    (D, phi, log_delta) :
        D         : (p, K) prior standard deviations for B_sample;
        phi       : (p, K) the drawn local shrinkage (new state);
        log_delta : (K,) the log of the drawn delta (new state).
    """
    B = jnp.asarray(B, dtype=_F64)

    key_phi, key_d = jax.random.split(key)

    # Step 4: local shrinkage given B and the CURRENT tau
    log_tau = jnp.cumsum(jnp.asarray(log_delta, dtype=_F64))
    phi = phi_sample(key_phi, B, log_tau, nu)

    # Step 5: column shrinkage increments given B and the NEW phi
    log_delta = delta_sample(key_d, B, phi, log_delta, a1, a2)

    D = prior_scales(phi, log_delta)
    return D, phi, log_delta
