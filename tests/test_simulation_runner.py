"""Exercise the four Section 6.1 entry points and interrupted runs on small matrices."""

from importlib import import_module
import json
import os

import jax
import numpy as np
import pytest

from simulation_studies import _runner, experiment1, experiment2
from simulation_studies._checkpoints import atomic_write_json, results_lock


@pytest.fixture
def small_study(tmp_path, monkeypatch):
    """Keep the real sampler, diagnostic kernels and files, with fewer variables."""
    for name in ("MGP_RESULTS_DIR", "MGP_MAX_REPS", "MGP_ALLOW_CPU"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_runner, "SIM_DIR", tmp_path)
    for scenario, experiment in enumerate((experiment1, experiment2), start=1):
        monkeypatch.setattr(experiment, "P", 8)
        monkeypatch.setattr(experiment, "N", 12)
        monkeypatch.setattr(experiment, "K_TRUE", 2)
        monkeypatch.setattr(experiment, "K_TRUNC", 3)
        name = f"build_scenario{scenario}_truth"
        builder = getattr(experiment, name)
        kwargs = dict(p=8, k_true=2)
        if scenario == 1:
            kwargs.update(stride=3, block_size=5)
        truth = builder(**kwargs)
        monkeypatch.setattr(experiment, name, lambda truth=truth: truth)
    return tmp_path


@pytest.mark.parametrize("scenario", [1, 2])
@pytest.mark.parametrize("method", ["ppca", "standard_normal"])
def test_scripts(small_study, scenario, method, monkeypatch):
    entry = import_module(f"simulation_studies.run_experiment{scenario}_{method}_mgp")
    original = _runner.GS_MGP
    chains = []

    def sample(X, **kwargs):
        assert jax.config.jax_default_matmul_precision == "highest"
        assert X.shape == (12, 8) and X.dtype == np.float32
        draws = original(X, **kwargs)
        chains.append(draws)
        return draws

    monkeypatch.setattr(_runner, "GS_MGP", sample)
    precision = jax.config.jax_default_matmul_precision
    payload = entry.main(["--smoke"])
    assert jax.config.jax_default_matmul_precision == precision
    directory = small_study / "smoke_results" / f"experiment{scenario}_{method}_mgp"
    assert not (small_study / "results").exists()
    assert json.loads((directory / "summary.json").read_text()) == payload
    assert payload["scenario"] == scenario and payload["init_method"] == method
    assert payload["smoke"] and payload["n_keep"] == 8
    if scenario == 2:
        assert payload["truth_seed"] == 12
    row = json.loads((directory / "checkpoint.json").read_text())["replications"]["0"]
    draws, = chains
    assert draws["B"].shape == (8, 8, 3)
    assert draws["B"].dtype == draws["sigma2"].dtype == np.float32
    assert draws["seed"] == row["seed"] == 908163775
    assert draws["initialization_method"] == method
    fields = {"rep_index", "seed", "ess_nonzero", "ess_zero", "relative_covariance_error", "sampling_sec"}
    if method == "standard_normal":
        fields.add("init_seed")
        assert row["init_seed"] == draws["initialization_info"]["init_seed"] == 265146708
    assert set(row) == fields
    assert payload["summary"]["sampling_sec_mean"] == row["sampling_sec"] == draws["sampling_sec"]
    assert set(payload["summary"]) == {
        "n_replications", "ess_nonzero_mean", "ess_zero_mean",
        "relative_covariance_error_mean", "relative_covariance_error_sd",
        "sampling_sec_mean", "sampling_sec_sd",
    }
    assert entry.run(directory, smoke=True) == payload
    assert len(chains) == 1


def test_driver_restores_precision_on_failure(monkeypatch):
    def fail(X, **kwargs):
        assert _runner.mgp.get_precision() == "float32"
        raise InterruptedError

    monkeypatch.setattr(_runner, "GS_MGP", fail)
    previous = _runner.mgp.set_precision("float64")
    try:
        with pytest.raises(InterruptedError):
            _runner._sample(np.eye(2), precision="float32", center=False, standardize=False)
        assert _runner.mgp.get_precision() == "float64"
    finally:
        _runner.mgp.set_precision(previous)


@pytest.mark.parametrize("scenario", [1, 2])
def test_dis_star_replays_short_gibbs_chains(small_study, monkeypatch, scenario):
    """Recreate the original diagnostics from real draws, then backfill only Dis*."""
    from simulation_studies import run_dis_star

    ex = _runner.SCENARIOS[scenario]
    for name, value in dict(N_REPLICATIONS=2, N_ITER=24, BURN_IN=8, THIN=2).items():
        monkeypatch.setattr(ex, name, value)
    monkeypatch.setattr(ex, "load_seeds", lambda: [13, 17])
    monkeypatch.setattr(ex, "load_init_seeds", lambda data_seeds: [23, 29])
    history = small_study / "history"
    means = {}
    sample = _runner.GS_MGP

    def capture(X, **kwargs):
        draws = sample(X, **kwargs)
        cov = [b @ b.T + np.diag(v) for b, v in zip(
            draws["B"].astype(np.float64), draws["sigma2"], strict=True)]
        means[kwargs["init_method"], kwargs["seed"]] = np.mean(cov, axis=0)
        return draws

    with monkeypatch.context() as patch:
        patch.setattr(_runner, "GS_MGP", capture)
        for start in run_dis_star.STARTS:
            _runner.run(scenario, start, history / f"experiment{scenario}_{start}_mgp")
    truth = getattr(ex, f"build_scenario{scenario}_truth")()[2]
    expected = [np.linalg.norm(means["ppca", seed] - means["standard_normal", seed])
                / np.linalg.norm(truth) for seed in ex.load_seeds()]
    monkeypatch.setattr(ex, "compute_replication_metrics", lambda *a, **kw: pytest.fail("reran ESS"))
    result = run_dis_star.run(history, small_study / "out", scenario=scenario, allow_cpu=True)
    summary = result[f"experiment{scenario}_mgp"]
    assert summary["re_mismatches"] == 0
    assert summary["dis_star_mean"] == pytest.approx(np.mean(expected), abs=1e-12)
    assert summary["dis_star_sd"] == pytest.approx(np.std(expected, ddof=1), abs=1e-12)


def test_schedule_and_cpu_guard(tmp_path, monkeypatch):
    for study in (experiment1, experiment2):
        for method in ("ppca", "standard_normal"):
            kwargs = _runner._model_kwargs(study, method, False)
            assert kwargs == dict(
                K=50, nu=3, a1=2.1, a2=3.1, a_sigma=1, b_sigma=0.3, init_method=method,
                center=False, standardize=False, precision="float32", graph=False, verbose=False,
                n_iter=20000, burn_in=10000, thin=10,
            )
    monkeypatch.delenv("MGP_ALLOW_CPU", raising=False)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    with pytest.raises(SystemExit, match="2"):
        _runner.main(1, "ppca", ["--results-dir", str(tmp_path)])
    for count in (0, -1, 51, 1.5, True):
        with pytest.raises(ValueError, match="max_reps"):
            _runner.run(1, "ppca", tmp_path, count)
    assert not list(tmp_path.iterdir())


def test_resume_after_interruption_and_preserve_larger_summary(small_study, monkeypatch):
    from simulation_studies.run_experiment2_standard_normal_mgp import main, run

    original = _runner._replication
    attempted = []

    def interrupt_once(experiment, config, i, *args):
        attempted.append(i)
        if attempted == [0, 1]:
            raise InterruptedError
        return original(experiment, config, i, *args)

    monkeypatch.setattr(_runner, "_replication", interrupt_once)
    monkeypatch.setenv("MGP_RESULTS_DIR", str(small_study))
    monkeypatch.setenv("MGP_MAX_REPS", "2")
    checkpoint = small_study / "checkpoint.json"
    summary = small_study / "summary.json"
    with pytest.raises(InterruptedError):
        main(["--smoke"])
    first = json.loads(checkpoint.read_text())["replications"]
    assert list(first) == ["0"] and not summary.exists()
    # A checkpoint from the previous version may include retired metrics.
    legacy = json.loads(checkpoint.read_text())
    legacy["replications"]["0"].update(
        loading_summary={"column_strength_mean": [3., 2., 1.]},
        compile_sec=1.2, initialization_sec=0.4,
    )
    atomic_write_json(checkpoint, legacy)
    result = main(["--smoke"])
    assert result["n_replications"] == 2
    rows = json.loads(checkpoint.read_text())["replications"]
    assert rows["0"] == first["0"]
    assert rows["1"]["init_seed"] == experiment2.load_init_seeds()[1]
    assert result["summary"]["ess_zero_mean"]["median"] == pytest.approx(
        np.mean([r["ess_zero"]["median"] for r in rows.values()])
    )
    assert run(small_study, 1, smoke=True)["n_replications"] == 1
    assert json.loads(summary.read_text()) == result
    assert attempted == [0, 1, 1]

    # Even a shorter prefix must validate the second cached seed.
    state = json.loads(checkpoint.read_text())
    for field in ("seed", "init_seed", "rep_index"):
        state["replications"]["1"][field] += 1
        checkpoint.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="Incompatible"):
            run(small_study, 1, smoke=True)
        state["replications"]["1"][field] -= 1
    assert json.loads(summary.read_text()) == result


def test_protect_existing_results(small_study):
    from simulation_studies.run_experiment1_ppca_mgp import run

    run(small_study, smoke=True)
    checkpoint = small_study / "checkpoint.json"
    output = small_study / "summary.json"
    before = checkpoint.read_bytes(), output.read_bytes()
    for scenario, init, smoke in ((2, "ppca", True), (1, "standard_normal", True), (1, "ppca", False)):
        with pytest.raises(ValueError, match="Incompatible"):
            _runner.run(scenario, init, small_study, 1, smoke=smoke)
    assert (checkpoint.read_bytes(), output.read_bytes()) == before
    state = json.loads(before[0])
    state["replications"]["0"]["sampling_sec"] = -1.
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="invalid diagnostic"):
        run(small_study, smoke=True)
    checkpoint.write_bytes(before[0])
    for key in ("ppca_q_rule", "hyperparameters", "device"):
        metadata = json.loads(before[1])
        del metadata[key]
        output.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="configuration changed"):
            run(small_study, smoke=True)
    output.write_bytes(before[1])
    checkpoint.write_text("{")
    with pytest.raises(ValueError, match="Incompatible"):
        run(small_study, smoke=True)
    checkpoint.unlink()
    with pytest.raises(ValueError, match="no matching checkpoint"):
        run(small_study, smoke=True)
    assert output.read_bytes() == before[1]


def test_original_runner_can_resume_legacy_default_offset(small_study, monkeypatch):
    from simulation_studies.run_experiment1_ppca_mgp import run

    key = "jax_random_seed_offset"
    original = jax.config.jax_random_seed_offset
    try:
        jax.config.update(key, 0)
        payload = run(small_study, smoke=True)
        checkpoint = small_study / "checkpoint.json"
        output = small_study / "summary.json"
        for path in (checkpoint, output):
            state = json.loads(path.read_text())
            assert state["device"].pop(key) == 0
            atomic_write_json(path, state)
        before = checkpoint.read_bytes(), output.read_bytes()
        monkeypatch.setattr(_runner, "_replication", lambda *a: pytest.fail("unexpected fit"))
        jax.config.update(key, 1)
        with pytest.raises(ValueError, match="configuration changed"):
            run(small_study, smoke=True)
        assert (checkpoint.read_bytes(), output.read_bytes()) == before
        jax.config.update(key, 0)
        assert run(small_study, smoke=True) == payload
        assert checkpoint.read_bytes() == before[0]
        # A new summary with an explicit zero can coexist with a legacy checkpoint.
        assert run(small_study, smoke=True) == payload
    finally:
        jax.config.update(key, original)


def test_atomic_write_failure_preserves_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    atomic_write_json(path, {"completed": 1})
    with pytest.raises(ValueError):
        atomic_write_json(path, {"value": np.nan})
    assert json.loads(path.read_text()) == {"completed": 1}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX file locks")
def test_one_writer_per_directory(tmp_path):
    with results_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another run"):
            with results_lock(tmp_path):
                pytest.fail("second writer acquired the lock")
    with results_lock(tmp_path):
        assert not list(tmp_path.iterdir())
