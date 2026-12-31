"""Constant-size diagnostics for a separate FP32 Gibbs run."""
from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._gaussian import Failure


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

    def describe(self):
        if not self.code:
            return None
        stage = Stage(int(self.stage))
        event = dict(sweep=int(self.sweep), stage=stage.name.lower(), row=int(self.row))
        if stage in (Stage.SCORE, Stage.LOADING, Stage.ETA_LAST):
            event.update(reason=Failure(int(self.code)).name, pivot=float(self.pivot))
        else:
            event.update(reason="INVALID_STATE")
        return event


class Report(NamedTuple):
    first_failure: _Event

    @classmethod
    def empty(cls):
        return cls(_Event(jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(-1), jnp.float32(0)))

    @property
    def failed(self):
        return self.first_failure.code != 0

    def draw(self, sweep, stage, info):
        return Report(self.first_failure.record(sweep, stage, info.failure, info.row, info.pivot))

    def check(self, sweep, stage, value):
        bad = ~jnp.isfinite(value)
        if stage != Stage.LOG_DELTA:
            bad |= value <= 0
        rows = jnp.any(bad.reshape(value.shape[0], -1), axis=1)
        failure = self.first_failure.record(sweep, stage, jnp.any(rows), jnp.argmax(rows))
        return self._replace(first_failure=failure)

    def as_dict(self):
        # Preserve the public report schema for callers of diagnose_gaussian().
        return dict(first_risk=None, first_failure=self.first_failure.describe(),
                    score_qr_count=0, loading_qr_count=0, eta_last_qr=False)
