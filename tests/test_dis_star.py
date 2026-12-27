"""Paired MGP discrepancy checks using synthetic histories and four-draw chains."""

import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from simulation_studies import ESS, _runner, run_dis_star as ds


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.delenv("MGP_MAX_REPS", raising=False)
    history, output = tmp_path / "results", tmp_path / "out"
    seeds, init_seeds = [13, 17], [23, 29]
    B, omega = np.array([[1.], [0.]]), np.array([2., 4.])
    truth = np.diag([3., 4.])
    ess = dict.fromkeys(ESS.ESS_SUMMARY_KEYS, 1.)
    calls = []
    for scenario, ex in _runner.SCENARIOS.items():
        for key, value in dict(N_REPLICATIONS=2, N=6, P=2, K_TRUE=1, K_TRUNC=1,
                               N_ITER=10, BURN_IN=2, THIN=2).items():
            monkeypatch.setattr(ex, key, value)
        monkeypatch.setattr(ex, "load_seeds", lambda: seeds)
        monkeypatch.setattr(ex, "load_init_seeds", lambda data_seeds: init_seeds)
        monkeypatch.setattr(ex, f"build_scenario{scenario}_truth", lambda: (B, omega, truth))
        for start in ("ppca", "standard_normal"):
            kwargs = _runner._model_kwargs(ex, start, smoke=False)
            with jax.default_matmul_precision("highest"):
                config = _runner._configuration(scenario, kwargs, smoke=False)
            rows = {}
            for i, seed in enumerate(seeds):
                delta = i + 1 if start == "standard_normal" else 0
                row = dict(rep_index=i, seed=seed, sampling_sec=1., ess_zero=ess, ess_nonzero=ess,
                           relative_covariance_error=np.sqrt(0.5 + delta**2) / 5,
                           compile_sec=0.1, initialization_sec=0.2, loading_summary={})
                if delta:
                    row["init_seed"] = init_seeds[i]
                rows[str(i)] = row
            folder = history / f"experiment{scenario}_{start}_mgp"
            folder.mkdir(parents=True)
            (folder / "checkpoint.json").write_text(json.dumps(dict(**config, replications=rows)))
            summary = ex.average_metrics_across_replications(list(rows.values()))
            report = dict(**config, n_replications=2, summary=summary)
            (folder / "summary.json").write_text(json.dumps(report))

    def sample(X, *, seed, init_seed=None, **kwargs):
        i = seeds.index(seed)
        normal = kwargs["init_method"] == "standard_normal"
        assert init_seed == (init_seeds[i] if normal else None)
        assert kwargs == _runner._model_kwargs(_runner.SCENARIOS[1], kwargs["init_method"], False)
        np.testing.assert_allclose(X, _runner.SCENARIOS[1].generate_dataset(seed, B, omega, n=6))
        calls.append((seed, kwargs["init_method"]))
        # E[B] = 0, but E[BB^T] has off-diagonal +1/2 or -1/2.
        b = np.array([1, -1, 0, 0], dtype=np.float32)[:, None, None]
        loadings = b * np.array([1, -1 if normal else 1], dtype=np.float32)[None, :, None]
        delta = i + 1 if normal else 0
        noise = np.array([[2.5, 3.5 + delta]] * 4, dtype=np.float32)
        noise[:, 1] += [-1, 1, -1, 1]
        return dict(B=loadings, sigma2=noise)

    monkeypatch.setattr(_runner, "_sample", sample)
    return SimpleNamespace(history=history, output=output, folder=output / "experiment1_mgp",
                           calls=calls, sample=sample,
                           options=dict(history_dir=history, output_dir=output, scenario=1,
                                        allow_cpu=True))


def test_mean_matches_draw_wise_float64_products():
    rng = np.random.default_rng(8)
    B = rng.normal(size=(7, 5, 3)).astype(np.float32)
    noise = rng.uniform(size=(7, 5)).astype(np.float32)
    expected = np.mean([b @ b.T + np.diag(s) for b, s in zip(B.astype(float), noise)], axis=0)
    with jax.enable_x64(True):
        actual = np.asarray(ds._covariance_mean(B, noise))
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_dis_star_and_read_only_history(study):
    s = study
    original = {p: p.read_bytes() for p in s.history.rglob("*") if p.is_file()}
    args = ["--history-dir", str(s.history), "--output-dir", str(s.output)]
    ds.main([*args, "--check-only"])
    assert not s.calls and not s.output.exists()
    summaries = ds.main([*args, "--allow-cpu"])
    assert set(summaries) == {"experiment1_mgp", "experiment2_mgp"}
    assert s.calls == [(13, "ppca"), (13, "standard_normal"),
                       (17, "ppca"), (17, "standard_normal")] * 2
    # Two off-diagonal differences of 1 and a diagonal difference of 1 or 2.
    expected = np.sqrt([3., 6.]) / 5
    for name, summary in summaries.items():
        assert summary["dis_star_mean"] == pytest.approx(expected.mean())
        assert summary["dis_star_sd"] == pytest.approx(expected.std(ddof=1))
        assert summary["re_mismatches"] == 0
        folder = s.output / name
        assert json.loads((folder / "summary.json").read_text()) == summary
        pairs = json.loads((folder / "checkpoint.json").read_text())["replications"]
        np.testing.assert_allclose([r["dis_star"] for r in pairs], expected)
        assert [(r["seed"], r["init_seed"]) for r in pairs] == [(13, 23), (17, 29)]
    assert {p: p.read_bytes() for p in s.history.rglob("*") if p.is_file()} == original


def test_historical_re_mismatch_is_reported(study, monkeypatch):
    def changed_draws(X, **kwargs):
        draws = study.sample(X, **kwargs)
        if kwargs["seed"] == 13 and kwargs["init_method"] == "ppca":
            draws["sigma2"][:, 1] += 1
        return draws

    monkeypatch.setattr(_runner, "_sample", changed_draws)
    result = ds.run(**study.options)["experiment1_mgp"]
    assert result["re_mismatches"] == 1
    assert result["max_abs_re_diff"] == pytest.approx((np.sqrt(1.5) - np.sqrt(0.5)) / 5)
    first = json.loads((study.folder / "checkpoint.json").read_text())["replications"][0]
    assert not first["ppca"]["matches"] and first["standard_normal"]["matches"]


def test_cpu_guard_and_prefix_limits(study, monkeypatch):
    options = dict(study.options, allow_cpu=False)
    monkeypatch.setattr(_runner, "_environment", lambda: {"platform": "cpu"})
    for value in (True, 0, 3, 1.5):
        with pytest.raises(ValueError, match="max_reps"):
            ds.run(**options, max_reps=value)
    with pytest.raises(RuntimeError, match="GPU"):
        ds.run(**options)
    assert not study.calls and not list(study.output.rglob("*.json"))


def _interrupt_second_start(study, monkeypatch, scenario=1):
    def interrupted(X, **kwargs):
        if kwargs["init_method"] == "standard_normal":
            raise InterruptedError
        return study.sample(X, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_runner, "_sample", interrupted)
        with pytest.raises(InterruptedError):
            ds.run(study.history, study.output, scenario=scenario, allow_cpu=True)
    assert study.calls == [(13, "ppca")]
    pending = study.output / f"experiment{scenario}_mgp" / "ppca_pending.npz"
    assert pending.exists()
    return pending


def test_resume_half_pair_and_preserve_longer_report(study, monkeypatch):
    pending = _interrupt_second_start(study, monkeypatch)
    summary = study.folder / "summary.json"
    ds.run(**study.options, max_reps=1)
    assert study.calls == [(13, "ppca"), (13, "standard_normal")]
    assert not pending.exists() and not summary.exists()
    ds.run(**study.options)
    complete = summary.read_bytes()
    ds.run(**study.options, max_reps=1)
    assert len(study.calls) == 4 and summary.read_bytes() == complete
    summary.unlink()
    ds.run(**study.options)
    assert len(study.calls) == 4 and summary.read_bytes() == complete


def test_resume_after_commit_before_removing_pending(study, monkeypatch):
    save = ds._save_checkpoint

    def stop_after_commit(job):
        save(job)
        if job.pairs:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(ds, "_save_checkpoint", stop_after_commit)
        with pytest.raises(InterruptedError):
            ds.run(**study.options)
    pending = study.folder / "ppca_pending.npz"
    assert ds.run(**study.options, check_only=True) == {"experiment1_mgp": 1}
    assert pending.exists()
    summary = ds.run(**study.options)["experiment1_mgp"]
    assert not pending.exists() and summary["n_replications"] == 2
    assert study.calls == [(13, "ppca"), (13, "standard_normal"),
                           (17, "ppca"), (17, "standard_normal")]


@pytest.mark.parametrize("fault", ["seed", "init_seed", "truth_seed", "schedule", "missing", "re"])
def test_preflight_checks_all_history_before_any_fit(study, fault):
    path = study.history / "experiment2_standard_normal_mgp" / "checkpoint.json"
    data = json.loads(path.read_text())
    if fault == "truth_seed":
        data["truth_seed"] += 1
    elif fault == "schedule":
        data["hyperparameters"]["thin"] += 1
    elif fault == "missing":
        del data["replications"]["1"]
    elif fault == "re":
        data["replications"]["1"]["relative_covariance_error"] = float("nan")
    else:
        data["replications"]["1"][fault] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ds.run(study.history, study.output, max_reps=1, allow_cpu=True)
    assert not study.calls and not study.output.exists()


@pytest.mark.parametrize("fault", ["mean", "population_sd", "changed_row"])
def test_preflight_compares_historical_re_summary_to_rows(study, fault):
    folder = study.history / "experiment2_standard_normal_mgp"
    checkpoint, summary = folder / "checkpoint.json", folder / "summary.json"
    rows = json.loads(checkpoint.read_text())
    report = json.loads(summary.read_text())
    if fault == "changed_row":
        rows["replications"]["1"]["relative_covariance_error"] += 0.01
        checkpoint.write_text(json.dumps(rows))
    else:
        if fault == "mean":
            report["summary"]["relative_covariance_error_mean"] += 0.01
        else:
            errors = [row["relative_covariance_error"] for row in rows["replications"].values()]
            report["summary"]["relative_covariance_error_sd"] = np.std(errors, ddof=0)
        summary.write_text(json.dumps(report))
    before = checkpoint.read_bytes(), summary.read_bytes()
    with pytest.raises(ValueError):
        ds.run(study.history, study.output, max_reps=1, check_only=True)
    assert not study.calls and not study.output.exists()
    assert (checkpoint.read_bytes(), summary.read_bytes()) == before


def test_history_summary_can_be_absent_or_cover_a_shorter_prefix(study):
    (study.history / "experiment1_ppca_mgp" / "summary.json").unlink()
    folder = study.history / "experiment1_standard_normal_mgp"
    first = json.loads((folder / "checkpoint.json").read_text())["replications"]["0"]
    path = folder / "summary.json"
    report = json.loads(path.read_text())
    report["n_replications"] = 1
    report["summary"] = _runner.SCENARIOS[1].average_metrics_across_replications([first])
    path.write_text(json.dumps(report))
    assert ds.run(**study.options, check_only=True) == {"experiment1_mgp": 0}
    report["summary"]["relative_covariance_error_sd"] = 0.01
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        ds.run(**study.options, check_only=True)
    assert not study.calls and not study.output.exists()


def test_legacy_seed_offset_and_nonzero_replay(study):
    key = "jax_random_seed_offset"
    original = jax.config.jax_random_seed_offset
    paths = list(study.history.rglob("*.json"))
    for path in paths:
        data = json.loads(path.read_text())
        assert data["device"].pop(key) == original
        path.write_text(json.dumps(data))
    before = [path.read_bytes() for path in paths]
    try:
        jax.config.update(key, 0)
        assert ds.run(**study.options, check_only=True) == {"experiment1_mgp": 0}
        jax.config.update(key, 7)
        for check_only in (True, False):
            with pytest.raises(ValueError, match=key):
                ds.run(**study.options, check_only=check_only)
        assert not study.calls and not study.output.exists()
        assert [path.read_bytes() for path in paths] == before

        for path in paths:
            data = json.loads(path.read_text())
            data["device"][key] = 7
            path.write_text(json.dumps(data))
        ds.run(**study.options, max_reps=1)
        checkpoint = study.folder / "checkpoint.json"
        state = json.loads(checkpoint.read_text())
        assert state["environment"][key] == 7
        assert ds.run(**study.options, check_only=True) == {"experiment1_mgp": 1}
        state.pop("checksum")
        state["environment"][key] = 0
        state["checksum"] = ds._digest(state)
        checkpoint.write_text(json.dumps(state))
        with pytest.raises(ValueError, match=key):
            ds.run(**study.options, check_only=True)
        assert study.calls == [(13, "ppca"), (13, "standard_normal")]
    finally:
        jax.config.update(key, original)


@pytest.mark.parametrize("offset", [False, 0.0, "0", None, jax.config.jax_random_seed_offset + 1])
def test_incompatible_seed_offset_in_second_start(study, offset):
    folder = study.history / "experiment2_standard_normal_mgp"
    for path in folder.glob("*.json"):
        data = json.loads(path.read_text())
        data["device"]["jax_random_seed_offset"] = offset
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="jax_random_seed_offset"):
        ds.run(study.history, study.output, allow_cpu=True)
    assert not study.calls and not study.output.exists()


@pytest.mark.parametrize("check_only", [True, False])
def test_pending_dataset_checked_before_any_scenario_fits(study, monkeypatch, check_only):
    pending = _interrupt_second_start(study, monkeypatch, scenario=2)
    before = pending.read_bytes()
    monkeypatch.setattr(_runner.SCENARIOS[2], "generate_dataset",
                        lambda seed, b, omega, n: np.zeros((n, 2)))
    with pytest.raises(ValueError, match="dataset"):
        ds.run(study.history, study.output, check_only=check_only, allow_cpu=True)
    assert study.calls == [(13, "ppca")] and pending.read_bytes() == before
    assert not (study.folder / "checkpoint.json").exists()


@pytest.mark.parametrize("fault", ["truncated", "environment"])
def test_invalid_pending_does_not_launch_second_fit(study, monkeypatch, fault):
    pending = _interrupt_second_start(study, monkeypatch)
    if fault == "truncated":
        pending.write_bytes(b"truncated")
    else:
        monkeypatch.setattr(jax, "__version__", "changed")
    before = pending.read_bytes()
    with pytest.raises(ValueError):
        ds.run(**study.options)
    assert study.calls == [(13, "ppca")] and pending.read_bytes() == before


def test_conflicting_output_and_tampered_checkpoint(study):
    with pytest.raises(ValueError):
        ds.run(study.history, study.history / "out", allow_cpu=True)
    ds.run(**study.options, max_reps=1)
    path = study.folder / "checkpoint.json"
    data = json.loads(path.read_text())
    data["replications"][0]["dis_star"] = 0.
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ds.run(**study.options)
    assert len(study.calls) == 2
