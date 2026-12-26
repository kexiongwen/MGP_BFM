"""Shared simulation settings, data generation and fixed-K Gibbs diagnostics."""

from pathlib import Path

import numpy as np

from . import ESS

SIM_DIR = Path(__file__).resolve().parent
SEED_PATH = SIM_DIR / "seed.txt"
INIT_SEED_PATH = SIM_DIR / "init_seed.txt"

N = 100
K_TRUE = 5
N_REPLICATIONS = 50
K_TRUNC = 50
N_ITER = 20_000
BURN_IN = 10_000
THIN = 10
N_KEEP = (N_ITER - BURN_IN) // THIN


def _read_seeds(path, expected_count, label):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    seeds = [int(line) for line in lines if line.strip()]
    if expected_count is not None and len(seeds) != expected_count:
        raise ValueError(f"Expected {expected_count} {label}, got {len(seeds)}")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"Expected unsigned 32-bit {label}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate {label} found")
    return seeds


def load_seeds(seed_path=None, expected_count=N_REPLICATIONS):
    """Read dataset seeds in replication order."""
    path = SEED_PATH if seed_path is None else seed_path
    return _read_seeds(path, expected_count, "seeds")


def load_init_seeds(init_seed_path=None, expected_count=N_REPLICATIONS, *, data_seeds=None):
    """Read initialization seeds and optionally check that the lists are disjoint."""
    path = INIT_SEED_PATH if init_seed_path is None else init_seed_path
    seeds = _read_seeds(path, expected_count, "init seeds")
    if data_seeds is not None and not set(seeds).isdisjoint(map(int, data_seeds)):
        raise ValueError("Initialization seeds must be disjoint from dataset seeds")
    return seeds


def generate_dataset(seed, B_true, omega_true, n=N):
    """Draw scores first, then residuals, using one independent generator per dataset."""
    rng = np.random.default_rng(int(seed))
    p, k_true = B_true.shape
    eta = rng.standard_normal((n, k_true))
    eps = rng.standard_normal((n, p)) * np.sqrt(omega_true)
    return eta @ B_true.T + eps


def generate_datasets(truth, seed_path, init_seed_path, n):
    """Generate the paired datasets under one fixed truth."""
    B_true, omega_true, Sigma_true = truth
    seeds = load_seeds(seed_path)
    init_seeds = load_init_seeds(init_seed_path, expected_count=len(seeds), data_seeds=seeds)
    return dict(
        seeds=seeds,
        init_seeds=init_seeds,
        B_true=B_true,
        omega_true=omega_true,
        Sigma_true=Sigma_true,
        datasets=[generate_dataset(seed, B_true, omega_true, n=n) for seed in seeds],
    )


def compute_replication_metrics(
    B_samples,
    sigma2_samples,
    sampling_sec,
    Sigma_true,
    *,
    Sigma_hat=None,
    sigma_true_norm=None,
    upper_masks=None,
):
    """Summarize one chain, using only transition execution time for sampling_sec.

    Pass a reusable ESS.prepare_covariance plan as upper_masks. By default the
    covariance error is computed directly from the compact posterior mean.
    """
    if B_samples.ndim != 3 or sigma2_samples.shape != B_samples.shape[:2]:
        raise ValueError("Expected B_samples (draws, p, K) and sigma2_samples (draws, p)")
    count, p, _ = B_samples.shape
    if Sigma_true.shape != (p, p):
        raise ValueError("Sigma_true must match the number of observed variables")
    if sigma_true_norm is None:
        sigma_true_norm = float(np.linalg.norm(Sigma_true, ord="fro"))
    if not isinstance(upper_masks, ESS.CovariancePlan):
        upper_masks = ESS.prepare_covariance(Sigma_true, count, upper_masks)
    metrics = ESS.summarize_replication(
        B_samples, sigma2_samples, upper_masks,
        include_error=Sigma_hat is None,
    )
    if Sigma_hat is None:
        error = metrics.pop("frobenius")
    else:
        error = np.linalg.norm(np.asarray(Sigma_hat, dtype=np.float64) - Sigma_true, ord="fro")
    metrics.update(
        relative_covariance_error=float(error / sigma_true_norm),
        sampling_sec=float(sampling_sec),
    )
    return metrics


def average_metrics_across_replications(replication_metrics):
    """Average each ESS statistic across replications, without pooling traces."""
    n_rep = len(replication_metrics)
    if n_rep == 0:
        raise ValueError("replication_metrics must be non-empty")
    ddof = 1 if n_rep > 1 else 0

    def mean_ess(partition):
        return {
            key: float(np.mean([rep[partition][key] for rep in replication_metrics]))
            for key in ESS.ESS_SUMMARY_KEYS
        }

    errors = [rep["relative_covariance_error"] for rep in replication_metrics]
    times = [rep["sampling_sec"] for rep in replication_metrics]
    return dict(
        n_replications=n_rep,
        ess_nonzero_mean=mean_ess("ess_nonzero"),
        ess_zero_mean=mean_ess("ess_zero"),
        relative_covariance_error_mean=float(np.mean(errors)),
        relative_covariance_error_sd=float(np.std(errors, ddof=ddof)),
        sampling_sec_mean=float(np.mean(times)),
        sampling_sec_sd=float(np.std(times, ddof=ddof)),
    )


def format_metrics_summary(label, summary):
    """Format ESS partitions, relative covariance error and pure sampling time."""
    def ess_line(condition, stats):
        return (
            f"  ESS (Sigma* {condition} 0): "
            f"Min={stats['min']:.1f}, 25%={stats['q25']:.1f}, Median={stats['median']:.1f}, "
            f"75%={stats['q75']:.1f}, Max={stats['max']:.1f}, Mean={stats['mean']:.1f}, "
            f"SD={stats['sd']:.1f}"
        )

    return "\n".join([
        f"[{label}] ({summary['n_replications']} replications)",
        ess_line("!=", summary["ess_nonzero_mean"]),
        ess_line("==", summary["ess_zero_mean"]),
        "  Relative covariance error: "
        f"{summary['relative_covariance_error_mean']:.4f} "
        f"({summary['relative_covariance_error_sd']:.4f})",
        "  Pure sampling time (s):    "
        f"{summary['sampling_sec_mean']:.2f} ({summary['sampling_sec_sd']:.2f})",
    ])
