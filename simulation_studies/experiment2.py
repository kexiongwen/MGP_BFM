"""Scenario 2. Sparse random loadings with heterogeneous residual variances."""

import numpy as np

from ._common import (
    BURN_IN, INIT_SEED_PATH, K_TRUE, K_TRUNC, N, N_ITER, N_KEEP, N_REPLICATIONS,
    SEED_PATH, THIN, average_metrics_across_replications, compute_replication_metrics,
    format_metrics_summary, generate_dataset, generate_datasets, load_init_seeds, load_seeds,
)
from .ESS import prepare_covariance

P = 1000
SPARSITY_ACTIVE_PROB = 1.0 / 3.0
NOISE_LOW = 0.1
NOISE_HIGH = 1.0
TRUTH_SEED = 12


def build_scenario2_truth(
    p=P,
    k_true=K_TRUE,
    truth_seed=TRUTH_SEED,
    active_prob=SPARSITY_ACTIVE_PROB,
    noise_low=NOISE_LOW,
    noise_high=NOISE_HIGH,
):
    """Draw a sparse loading matrix and residual variances once per study."""
    rng = np.random.default_rng(int(truth_seed))
    active_mask = rng.binomial(1, active_prob, size=(p, k_true))
    B_true = active_mask * rng.uniform(0.0, 1.0, size=(p, k_true))
    omega_true = rng.uniform(noise_low, noise_high, size=p)
    Sigma_true = B_true @ B_true.T + np.diag(omega_true)
    return B_true, omega_true, Sigma_true


def generate_scenario2_datasets(seed_path=None, n=N, truth_seed=TRUTH_SEED, *, init_seed_path=None):
    """Return datasets sharing the truth generated independently by truth_seed."""
    truth = build_scenario2_truth(truth_seed=truth_seed)
    bundle = generate_datasets(truth, seed_path, init_seed_path, n)
    bundle["truth_seed"] = truth_seed
    return bundle
