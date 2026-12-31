"""Check the independent FP32 diagnostic scan against the MGP key schedule."""
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mgp import GibbsMGP, get_precision, set_precision
from mgp._gs._diagnostics import Report, Stage
from mgp._gs._gaussian import Failure, GaussianInfo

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


def test_nonfinite_score_precision_reported_before_loading():
    X = jnp.zeros((3, 2), jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(12), 2)
    B = jnp.array([[2.**70, 0.], [0., 0.]], X.dtype)
    state = (B, jnp.ones(2, X.dtype), jnp.ones_like(B), jnp.zeros(2, X.dtype))
    report = jax.device_get(driver._diagnose(state, keys[:1], keys[1], X,
                                            3., 2.1, 3.1, 1., .3)).as_dict()
    event = report["first_failure"]
    assert (event["sweep"], event["stage"], event["reason"], event["row"]) == (
        1, "score", "SCALE", -1)
    assert report["first_risk"] is None and report["score_qr_count"] == 0


@pytest.mark.parametrize("bad_sweep", [1, 3, 5, 6], ids=["burn", "skipped", "tail", "extra"])
def test_first_failure_including_unretained_sweeps(monkeypatch, bad_sweep):
    # With 5 iterations, burn-in 2 and thin 2, only sweep 4 is retained.
    # Reconstruct the prior-start keys independently, including eta_last.
    _, chain = jax.random.split(jax.random.PRNGKey(47))
    keys = jax.random.split(chain, 6)
    fail_key = keys[-1] if bad_sweep == 6 else jax.random.split(keys[bad_sweep - 1], 4)[3]

    original_scores = driver._draw_scores_checked
    original_loadings = driver._draw_loadings_checked

    def scores(key, X, B, sigma2):
        corrupted = B.at[0, 0].set(jnp.where(jnp.all(key == fail_key), 2.**80, B[0, 0]))
        return original_scores(key, X, corrupted, sigma2)

    def loadings(key, X, D, eta, sigma2):
        corrupted = D.at[-1, 0].set(jnp.where(jnp.all(key == fail_key), 2.**80, D[-1, 0]))
        return original_loadings(key, X, corrupted, eta, sigma2)

    # Use the same real, overflowing linear system in the diagnostic and fit paths.
    for module, fn, replacement in [("eta_sample", "_draw_scores_checked", scores),
                                     ("B_sample", "_draw_loadings_checked", loadings)]:
        monkeypatch.setattr(import_module("mgp._gs." + module), fn, replacement)
        monkeypatch.setattr(driver, fn, replacement)
    # Isolate the injected keys from the regular compiled runners.
    monkeypatch.setattr(driver, "_run_burn", jax.jit(lambda *a: driver._run_burn_impl(*a)))
    monkeypatch.setattr(driver, "_run_keep", jax.jit(
        lambda *a, thin: driver._run_keep_impl(*a, thin), static_argnames=("thin",)))
    monkeypatch.setattr(driver, "_diagnose", jax.jit(lambda *a: driver._diagnose_impl(*a)))
    probe = GibbsMGP(K=2, precision="float32", n_iter=5, burn_in=2, thin=2,
                     seed=47, verbose=False)
    report = probe.diagnose_gaussian(np.eye(3))
    failure = report["first_failure"]
    assert failure["sweep"] == bad_sweep and failure["reason"] == "SCALE"
    assert report["first_risk"] is None and not report["eta_last_qr"]
    assert report["score_qr_count"] == report["loading_qr_count"] == 0
    if bad_sweep == 6:
        assert failure["stage"] == "eta_last" and failure["row"] == -1
    else:
        assert failure["stage"] == "loading" and failure["row"] == 2
    with pytest.raises(FloatingPointError, match="eta_last" if bad_sweep == 6 else "chunk"):
        probe.fit(np.eye(3))
    assert not hasattr(probe, "B_samples_")


def test_first_invalid_state_and_loading_row():
    info = GaussianInfo(Failure.SAMPLE, row=4, pivot=.3)
    report = Report.empty().draw(3, Stage.LOADING, info)
    result = jax.device_get(report).as_dict()
    assert result["first_failure"]["row"] == 4 and result["first_risk"] is None
    report = Report.empty().check(2, Stage.SIGMA2, jnp.array([.1, 0.]))
    report = report.check(3, Stage.LOG_DELTA, jnp.array([jnp.inf]))
    assert jax.device_get(report).as_dict()["first_failure"] == dict(
        stage="sigma2", sweep=2, reason="INVALID_STATE", row=1)
