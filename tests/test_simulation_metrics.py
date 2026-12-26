"""Simulation reference values and direct NumPy checks independent of the JAX FFT."""

import hashlib

import numpy as np
import pytest

from simulation_studies import ESS, experiment1, experiment2


def test_seed_tables_and_validation(tmp_path):
    # File digests and the numerical fixtures below are from SRSR_GS at 5f42109.
    seeds = experiment1.load_seeds()
    init_seeds = experiment1.load_init_seeds(data_seeds=seeds)
    assert len(seeds) == len(init_seeds) == 50
    assert seeds == experiment2.load_seeds()
    assert init_seeds == experiment2.load_init_seeds()
    for values, digest in (
        (seeds, "228b3730762d04ed5b94f01b0647f03caaf837d496831b29b680168835434b16"),
        (init_seeds, "3f3f9087a8b5b033a527f4bfb527fe410a81f736725cf93e50635e1ebdcb8399"),
    ):
        data = "".join(f"{value}\n" for value in values)
        assert hashlib.sha256(data.encode()).hexdigest() == digest
    with pytest.raises(ValueError, match="disjoint"):
        experiment1.load_init_seeds(data_seeds=init_seeds)
    path = tmp_path / "invalid.txt"
    path.write_text("1\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 50"):
        experiment1.load_seeds(path)
    with pytest.raises(ValueError, match="Duplicate"):
        experiment1.load_seeds(path, expected_count=2)
    path.write_text("0\n4294967296\n", encoding="utf-8")
    with pytest.raises(ValueError, match="32-bit"):
        experiment1.load_seeds(path, expected_count=2)


@pytest.mark.parametrize("experiment, generate, p, nnz, upper_nnz, fro_norm, first, last", [
    (experiment1, experiment1.generate_scenario1_datasets, 1956, 2500, 588986,
     1185.2949000143383, 0.0729617982689434, -0.7491443027096962),
    (experiment2, experiment2.generate_scenario2_datasets, 1000, 1743, 235814,
     287.2448875833553, 0.03784995295598451, 0.7723940751648135),
])
def test_reference_designs(experiment, generate, p, nnz, upper_nnz, fro_norm, first, last):
    assert (experiment.N, experiment.P, experiment.K_TRUE, experiment.K_TRUNC) == (100, p, 5, 50)
    assert (experiment.N_ITER, experiment.BURN_IN, experiment.THIN, experiment.N_KEEP) == (
        20_000, 10_000, 10, 1000,
    )
    bundle = generate(n=2)
    assert len(bundle["datasets"]) == experiment.N_REPLICATIONS == 50
    assert bundle["seeds"] == experiment.load_seeds()
    assert bundle["init_seeds"] == experiment.load_init_seeds()
    B, omega, truth = bundle["B_true"], bundle["omega_true"], bundle["Sigma_true"]
    assert B.shape == (p, 5) and omega.shape == (p,)
    assert np.count_nonzero(B) == nnz
    assert np.count_nonzero(np.triu(truth)) == upper_nnz
    assert np.linalg.norm(truth, "fro") == pytest.approx(fro_norm, rel=1e-12)
    if experiment is experiment1:
        np.testing.assert_array_equal(omega, np.ones(p))
        np.testing.assert_array_equal(B.T @ B, 500 * np.eye(5) + 136 * (np.eye(5, k=1) + np.eye(5, k=-1)))
    else:
        assert bundle["truth_seed"] == 12
        assert omega.sum() == pytest.approx(539.9607721136358, rel=1e-12)
    X = experiment.generate_dataset(bundle["seeds"][0], B, omega)
    assert X.shape == (100, p)
    np.testing.assert_allclose([X[0, 0], X[-1, -1]], [first, last], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(
        bundle["datasets"][-1], experiment.generate_dataset(bundle["seeds"][-1], B, omega, n=2)
    )


def _direct_ess(trace):
    """Pair ordinary autocovariance sums and truncate at the first nonpositive pair."""
    n = len(trace)
    if n < 4 or np.ptp(trace) == 0:
        return np.nan
    x = np.asarray(trace, dtype=np.float64)
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[n - 1:]
    previous = np.inf
    total = 0.0
    for lag in range(0, n - 1, 2):
        pair = (ac[lag] + ac[lag + 1]) / ac[0]
        if pair <= 0:
            break
        previous = min(previous, pair)
        total += previous
    return n / max(1.0, 2 * total - 1)


@pytest.mark.parametrize("count", [3, 17, 1000])
def test_trace_ess_matches_direct_autocovariance(count):
    rng = np.random.default_rng(117)
    traces = np.stack([
        rng.normal(size=count).cumsum(),
        np.arange(count) % 2,
        np.full(count, 0.1),
    ])
    expected = [_direct_ess(x) for x in traces]
    np.testing.assert_allclose(ESS._trace_ess(traces), expected, rtol=1e-11, equal_nan=True)


def _direct_stats(values):
    return dict(
        min=np.nanmin(values), q25=np.nanquantile(values, 0.25),
        median=np.nanmedian(values), q75=np.nanquantile(values, 0.75),
        max=np.nanmax(values), mean=np.nanmean(values), sd=np.nanstd(values),
    )


def test_fixed_k_diagnostics_against_direct_draws():
    # Two full 64-row blocks plus a tail exercise all covariance block layouts.
    rng = np.random.default_rng(243)
    count, p, k = 17, 129, 3
    B = rng.normal(size=(count, p, k)).cumsum(axis=0).astype(np.float32)
    noise = rng.uniform(0.1, 1.0, size=(count, p)).astype(np.float32)
    B64 = B.astype(np.float64)
    cov = np.stack([b @ b.T + np.diag(s) for b, s in zip(B64, noise, strict=True)])
    cov_ess = np.apply_along_axis(_direct_ess, 0, cov)
    direct = dict(covariance_mean=cov.mean(axis=0), covariance_ess=cov_ess)
    diagnostics = ESS.chain_diagnostics(B, noise)
    assert diagnostics.keys() == direct.keys()
    for key, expected in direct.items():
        assert diagnostics[key].dtype == np.float64
        np.testing.assert_allclose(diagnostics[key], expected, atol=1e-11, rtol=1e-11)

    # Nonzero truth includes the diagonal and only a subset of off-diagonal entries.
    truth = np.eye(p) + np.outer(np.arange(p) % 2, np.arange(p) % 2)
    plan = experiment1.prepare_covariance(truth, count)
    metrics = experiment1.compute_replication_metrics(B, noise, 1.25, truth, upper_masks=plan)
    assert metrics.keys() == {
        "ess_nonzero", "ess_zero", "relative_covariance_error", "sampling_sec",
    }
    upper = np.triu_indices(p)
    nonzero = truth[upper] != 0
    for key, mask in (("ess_nonzero", nonzero), ("ess_zero", ~nonzero)):
        assert metrics[key] == pytest.approx(_direct_stats(cov_ess[upper][mask]), rel=1e-11)
    error = np.linalg.norm(cov.mean(axis=0) - truth, "fro") / np.linalg.norm(truth, "fro")
    assert metrics["relative_covariance_error"] == pytest.approx(error, rel=1e-11)
    assert metrics["sampling_sec"] == 1.25


def test_recovery_error_uses_draw_wise_covariances_under_sign_changes():
    # Each draw occurs with both signs, which leaves its covariance unchanged.
    draws = np.array([[1, 1, 1], [1, 1, -1], [2, 2, 2], [2, 2, -2]], dtype=np.float32)
    B = np.concatenate([draws, -draws])[:, :, None]
    noise = np.ones(B.shape[:2], dtype=np.float32)
    truth = np.array([[3.5, 2.5, 0], [2.5, 3.5, 0], [0, 0, 3.5]])
    diagnostics = ESS.chain_diagnostics(B, noise)
    np.testing.assert_array_equal(diagnostics["covariance_mean"], truth)
    metrics = experiment2.compute_replication_metrics(B, noise, 0.25, truth)
    assert metrics["relative_covariance_error"] == 0


def test_summary_averages_replications_and_uses_sample_sd():
    def rep(offset):
        return dict(
            ess_nonzero=_direct_stats(np.arange(1, 6) + offset),
            ess_zero=_direct_stats(np.arange(6, 11) + offset),
            relative_covariance_error=0.1 + 0.05 * offset,
            sampling_sec=2 + offset,
        )

    single = experiment1.average_metrics_across_replications([rep(0)])
    assert single["relative_covariance_error_sd"] == single["sampling_sec_sd"] == 0
    summary = experiment2.average_metrics_across_replications([rep(0), rep(2)])
    assert summary.keys() == {
        "n_replications", "ess_nonzero_mean", "ess_zero_mean",
        "relative_covariance_error_mean", "relative_covariance_error_sd",
        "sampling_sec_mean", "sampling_sec_sd",
    }
    assert summary["n_replications"] == 2
    assert summary["ess_nonzero_mean"] == pytest.approx(_direct_stats(np.arange(2, 7)))
    assert summary["ess_zero_mean"] == pytest.approx(_direct_stats(np.arange(7, 12)))
    assert summary["relative_covariance_error_mean"] == pytest.approx(0.15)
    assert summary["relative_covariance_error_sd"] == pytest.approx(0.1 / np.sqrt(2))
    assert summary["sampling_sec_mean"] == 3
    assert summary["sampling_sec_sd"] == pytest.approx(np.sqrt(2))
    text = experiment1.format_metrics_summary("Demo", summary)
    assert text.startswith("[Demo] (2 replications)\n  ESS (Sigma* != 0): Min=2.0")
    assert text.endswith("  Pure sampling time (s):    3.00 (1.41)")
