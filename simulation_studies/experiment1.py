"""Scenario 1. Overlapping blocks with unit residual variances."""

import numpy as np

from ._common import (
    BURN_IN, INIT_SEED_PATH, K_TRUE, K_TRUNC, N, N_ITER, N_KEEP, N_REPLICATIONS,
    SEED_PATH, THIN, average_metrics_across_replications, compute_replication_metrics,
    format_metrics_summary, generate_dataset, generate_datasets, load_init_seeds, load_seeds,
)
from .ESS import prepare_covariance

P = 1956
BLOCK_STRIDE = 364
BLOCK_SIZE = 500


def build_scenario1_truth(p=P, k_true=K_TRUE, stride=BLOCK_STRIDE, block_size=BLOCK_SIZE):
    """Construct overlapping indicator columns, residual variances and covariance."""
    if stride * (k_true - 1) + block_size > p:
        raise ValueError("Block layout exceeds ambient dimension p")
    B_true = np.zeros((p, k_true), dtype=np.float64)
    for k in range(k_true):
        start = stride * k
        B_true[start:start + block_size, k] = 1.0
    omega_true = np.ones(p, dtype=np.float64)
    Sigma_true = B_true @ B_true.T + np.diag(omega_true)
    return B_true, omega_true, Sigma_true


def generate_scenario1_datasets(seed_path=None, n=N, *, init_seed_path=None):
    """Return the truth, seeds and datasets in replication order."""
    return generate_datasets(build_scenario1_truth(), seed_path, init_seed_path, n)
