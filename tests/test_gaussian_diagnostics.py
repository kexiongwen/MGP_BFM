"""Check the independent FP32 diagnostic scan against the MGP key schedule."""
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgp import GibbsMGP, get_precision, set_precision
from mgp._gs._diagnostics import Report, Stage
from mgp._gs._gaussian import Failure, GaussianInfo, Risk

driver = import_module("mgp._gs.GS_MGP")


def test_separate_diagnostic_keeps_fit_and_precision():
    X = np.random.default_rng(45).normal(size=(7, 5))
    model = GibbsMGP(K=2, seed=137, precision="float32", init_method="ppca",
                     center=True, standardize=True, n_iter=4, burn_in=1, thin=2,
                     verbose=False).fit(X)
    saved = vars(model).copy()
    previous = set_precision("float64")
    try:
        result = model.diagnose_gaussian(X + 3.)
        assert get_precision() == "float64"
        assert result == dict(seed=137, first_risk=None, first_failure=None,
                              score_qr_count=0, loading_qr_count=0, eta_last_qr=False)
        assert vars(model).keys() == saved.keys()
        assert all(getattr(model, k) is v for k, v in saved.items())
        with pytest.raises(ValueError, match="float32"):
            GibbsMGP(K=2, precision="float64").diagnose_gaussian(X)
    finally:
        set_precision(previous)


def test_real_score_risk_and_unrecoverable_failure():
    X = jnp.zeros((3, 2), jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(12), 2)
    for amplitude, fails in [(4096., False), (2.**26, True)]:
        B = jnp.array([[amplitude, amplitude], [0., 0.]], X.dtype)
        state = (B, jnp.ones(2, X.dtype), jnp.ones_like(B), jnp.zeros(2, X.dtype))
        report = jax.device_get(driver._diagnose(state, keys[:1], keys[1], X,
                                                3., 2.1, 3.1, 1., .3)).as_dict()
        assert report["score_qr_count"] == 1
        event = report["first_risk"]
        assert (event["sweep"], event["stage"], event["reason"], event["row"]) == (
            1, "score", "SPECTRUM", -1)
        if fails:
            assert report["first_failure"]["reason"] == "QR_FACTOR"
            assert report["loading_qr_count"] == 0 and not report["eta_last_qr"]
        else:
            assert report["first_failure"] is None


@pytest.mark.parametrize("bad_sweep", [1, 3, 5, 6], ids=["burn", "skipped", "tail", "extra"])
def test_first_failure_including_unretained_sweeps(monkeypatch, bad_sweep):
    # With 5 iterations, burn-in 2 and thin 2, only sweep 4 is retained.
    # Reconstruct the prior-start keys independently, including eta_last.
    _, chain = jax.random.split(jax.random.PRNGKey(47))
    keys = jax.random.split(chain, 6)
    fail_key = keys[-1] if bad_sweep == 6 else jax.random.split(keys[bad_sweep - 1], 4)[3]

    def scores(key, X, B, sigma2):
        failure = jnp.where(jnp.all(key == fail_key), Failure.QR_FACTOR, 0)
        return jnp.ones((2, 3), X.dtype), GaussianInfo(failure, Risk.SPECTRUM, -1, .1)

    def loadings(key, X, D, eta, sigma2):
        failure = jnp.where(jnp.all(key == fail_key), Failure.QR_SOLVE, 0)
        return D, GaussianInfo(failure, Risk.GRAM, 1, .2, 0)

    monkeypatch.setattr(driver, "_draw_scores_checked", scores)
    monkeypatch.setattr(driver, "_draw_loadings_checked", loadings)
    # Give each injected key its own trace, isolated from production JIT caches.
    monkeypatch.setattr(driver, "_diagnose", jax.jit(lambda *a: driver._diagnose_impl(*a)))
    probe = GibbsMGP(K=2, precision="float32", n_iter=5, burn_in=2, thin=2,
                     seed=47, verbose=False)
    report = probe.diagnose_gaussian(np.eye(3))
    assert report["first_risk"]["sweep"] == 1
    assert report["first_risk"]["stage"] == "score"
    failure = report["first_failure"]
    assert failure["sweep"] == bad_sweep
    assert report["score_qr_count"] == report["loading_qr_count"] == min(5, bad_sweep)
    assert report["eta_last_qr"] == (bad_sweep == 6)
    if bad_sweep == 6:
        assert failure["stage"] == "eta_last" and failure["row"] == -1
    else:
        assert failure["stage"] == "loading" and failure["row"] == 1
    assert not hasattr(probe, "B_samples_")


def test_distinct_risk_and_failure_rows_and_first_invalid_state():
    info = GaussianInfo(Failure.QR_SOLVE, Risk.GRAM, 4, .3, 1)
    report = Report.empty().draw(3, Stage.LOADING, info)
    result = jax.device_get(report).as_dict()
    assert result["first_failure"]["row"] == 4 and result["first_risk"]["row"] == 1
    report = Report.empty().check(2, Stage.SIGMA2, jnp.array([.1, 0.]))
    report = report.check(3, Stage.LOG_DELTA, jnp.array([jnp.inf]))
    assert jax.device_get(report).as_dict()["first_failure"] == dict(
        stage="sigma2", sweep=2, reason="INVALID_STATE", row=1)
