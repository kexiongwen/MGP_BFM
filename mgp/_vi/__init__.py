"""CAVI for the MGP-shrunk Bayesian factor model.

JAX implementation of the single-study CAVI algorithm of MGP_CAVI.md:
Bayesian factor analysis with the multiplicative gamma process (MGP)
shrinkage prior of Bhattacharya & Dunson (2011), the mean-field family
and optimal variational posteriors of Section 3.1, and the closed-form
ELBO of Section 3.3.

All modules compute in the package working precision: float32 as the
process-wide default, switchable with :func:`mgp.set_precision`; the
:class:`mgp.CaviMGP` estimator defaults to float64 and applies it for the
duration of ``fit``.  JAX's x64 mode is enabled at the top-level import.
The spectral, spectral-varimax and PPCA starts use a host float64 SVD.
Each initializes surplus loading means to zero and uses deterministic
variational updates.

Public API
----------
CAVI           : full CAVI driver (chunked lax.while_loop; optional
                 XLA command buffers on GPU)
elbo           : standalone closed-form ELBO at a saved state (diagnostic)
elbo_const     : constant term of the closed-form ELBO (host, once per run)
plot_elbo      : ELBO trajectory plot (lazy matplotlib import)
spectral_initialization : build the initial MGP variational state, with
                 optional varimax rotation

Runtime dependencies: JAX/jaxlib and NumPy only.
"""

from .VI import CAVI, elbo, elbo_const, plot_elbo
from .spectral_initialization import spectral_initialization

__all__ = ["CAVI", "elbo", "elbo_const", "plot_elbo", "spectral_initialization"]
