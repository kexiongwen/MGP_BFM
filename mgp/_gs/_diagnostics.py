"""Constant-size diagnostics for a separate FP32 Gibbs run."""
from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._gaussian import Failure, Risk


class Stage(IntEnum):
    SCORE = 1
    LOADING = 2
    PHI = 3
    LOG_DELTA = 4
    SIGMA2 = 5
    ETA_LAST = 6


class _Event(NamedTuple):
    sweep: jax.Array
    stage: jax.Array
    code: jax.Array
    row: jax.Array
    pivot: jax.Array

    def record(self, sweep, stage, code, row, pivot=0.):
        take = (self.code == 0) & (code != 0)
        new = _Event(jnp.int32(sweep), jnp.int32(stage), jnp.int32(code),
                     jnp.int32(row), jnp.float32(pivot))
        return jax.tree.map(lambda old, value: jnp.where(take, value, old), self, new)

    def describe(self, codes):
        if not self.code:
            return None
        stage = Stage(int(self.stage))
        event = dict(sweep=int(self.sweep), stage=stage.name.lower(), row=int(self.row))
        if stage in (Stage.SCORE, Stage.LOADING, Stage.ETA_LAST):
            event.update(reason=codes(int(self.code)).name, pivot=float(self.pivot))
        else:
            event.update(reason="INVALID_STATE")
        return event


class Report(NamedTuple):
    first_risk: _Event
    first_failure: _Event
    score_qr_count: jax.Array
    loading_qr_count: jax.Array
    eta_last_qr: jax.Array

    @classmethod
    def empty(cls):
        zero = jnp.int32(0)
        empty = _Event(zero, zero, zero, jnp.int32(-1), jnp.float32(0))
        return cls(empty, empty, zero, zero, jnp.bool_(False))

    @property
    def failed(self):
        return self.first_failure.code != 0

    def draw(self, sweep, stage, info):
        # The row that triggered QR can differ from the one that failed.
        risk = self.first_risk.record(sweep, stage, info.risk, info.risk_row, info.pivot)
        failure = self.first_failure.record(sweep, stage, info.failure, info.row, info.pivot)
        qr = info.risk != 0
        return Report(risk, failure, self.score_qr_count + (qr & (stage == Stage.SCORE)),
                      self.loading_qr_count + (qr & (stage == Stage.LOADING)),
                      self.eta_last_qr | (qr & (stage == Stage.ETA_LAST)))

    def check(self, sweep, stage, value):
        bad = ~jnp.isfinite(value)
        if stage != Stage.LOG_DELTA:
            bad |= value <= 0
        rows = jnp.any(bad.reshape(value.shape[0], -1), axis=1)
        failure = self.first_failure.record(sweep, stage, jnp.any(rows), jnp.argmax(rows))
        return self._replace(first_failure=failure)

    def as_dict(self):
        return dict(first_risk=self.first_risk.describe(Risk),
                    first_failure=self.first_failure.describe(Failure),
                    score_qr_count=int(self.score_qr_count),
                    loading_qr_count=int(self.loading_qr_count),
                    eta_last_qr=bool(self.eta_last_qr))
