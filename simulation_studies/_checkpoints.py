"""Per-replication JSON storage, adapted from SRSR_GS at 5f42109."""

from contextlib import contextmanager
import errno
import json
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

from .ESS import ESS_SUMMARY_KEYS
from ._common import average_metrics_across_replications


@contextmanager
def results_lock(directory: Path):
    """Protect the full read/compute/write cycle on local macOS and Linux filesystems."""
    directory.mkdir(parents=True, exist_ok=True)
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another run is writing to {directory}") from exc
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                raise
            warnings.warn(f"Locking unavailable. Use one writer for {directory}.", RuntimeWarning)
        yield
    finally:
        os.close(fd)


@contextmanager
def atomic_output(path: Path):
    """Replace a checkpoint only once its complete contents are on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict) -> None:
    with atomic_output(path) as stream:
        stream.write((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode())


def _check_summary(state, checkpoint, completed):
    """An interrupted extension can leave a valid summary of an earlier prefix."""
    count = state["n_replications"]
    summary = state["summary"]
    if (type(count) is not int or not 1 <= count <= len(completed)
            or any(str(i) not in completed for i in range(count))
            or type(summary["n_replications"]) is not int or summary["n_replications"] != count
            or state.get("device") != checkpoint.get("device")):
        raise ValueError("summary has no matching checkpoint")
    expected = average_metrics_across_replications([completed[str(i)] for i in range(count)])
    for field in ("relative_covariance_error_mean", "relative_covariance_error_sd"):
        value = summary[field]
        if (type(value) not in (int, float) or not isfinite(value) or value < 0
                or not isclose(value, expected[field], rel_tol=1e-12, abs_tol=1e-14)):
            raise ValueError(f"summary {field} disagrees with checkpoint")


def read_checkpoint(ckpt_path, summary_path, config, seeds, *, init_seeds=None):
    """Validate a study and its optional summary without modifying either file."""
    checkpoint = {}
    completed = {}
    for path in (ckpt_path, summary_path):
        if not path.exists():
            continue
        message = (
            f"Incompatible {path} for scenario {config['scenario']} "
            f"({config['init_method']}, MGP). Choose a different --results-dir "
            "or MGP_RESULTS_DIR to preserve existing results."
        )
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(state, dict) and isinstance(state.get("device"), dict):
                # Legacy histories omitted the JAX default. Normalize only in memory.
                offset = state["device"].setdefault("jax_random_seed_offset", 0)
                if type(offset) is not int:
                    raise ValueError("invalid jax_random_seed_offset")
            if not isinstance(state, dict) or any(state.get(k) != v for k, v in config.items()):
                raise ValueError("run configuration changed")
            if path == summary_path:
                _check_summary(state, checkpoint, completed)
                continue
            checkpoint = state
            completed = state["replications"]
            if not isinstance(completed, dict):
                raise ValueError("invalid replications")
            for key, rep in completed.items():
                i = int(key)
                if (str(i) != key or not 0 <= i < len(seeds) or rep["rep_index"] != i
                        or rep["seed"] != seeds[i]
                        or rep.get("init_seed") != (init_seeds[i] if init_seeds is not None else None)):
                    raise ValueError(f"replication {key} has incompatible seeds or index")
                check_metrics(rep)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{message} ({exc})") from exc
    return checkpoint


def load_replications(ckpt_path, summary_path, config, seeds, *, init_seeds=None):
    """Resume an original study, migrating superseded metrics only on this path."""
    state = read_checkpoint(ckpt_path, summary_path, config, seeds, init_seeds=init_seeds)
    completed = state.get("replications", {})
    changed = False
    for rep in completed.values():
        for field in ("loading_summary", "compile_sec", "initialization_sec"):
            if field in rep:
                del rep[field]
                changed = True
    if changed:
        atomic_write_json(ckpt_path, dict(**config, replications=completed))
    return completed


def check_metrics(rep):
    """Reject partial or damaged rows before they can be treated as complete."""
    values = [
        rep["relative_covariance_error"], rep["sampling_sec"],
        *(rep[group][field] for group in ("ess_nonzero", "ess_zero") for field in ESS_SUMMARY_KEYS),
    ]
    if not all(isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid diagnostic or timing")
