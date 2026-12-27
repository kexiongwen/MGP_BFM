"""Backfill Section 6.1 Dis* for MGP, following SRSR_GS/simulation_studies/run_dis_star.py.

    python simulation_studies/run_dis_star.py --check-only
    python simulation_studies/run_dis_star.py --scenario 1 --max-reps 1
    python simulation_studies/run_dis_star.py

The original results are read-only. Each scenario has a separate resumable
checkpoint, a temporary PPCA covariance between fits and a final summary.
Review re_mismatches before using the summary with the original RE table.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from zipfile import BadZipFile

import jax
import jax.numpy as jnp
import numpy as np

if "__file__" in globals():
    SIM_DIR = Path(__file__).resolve().parent
else:  # Colab exec -f
    SIM_DIR = Path.cwd().resolve()
    if SIM_DIR.name != "simulation_studies":
        SIM_DIR /= "simulation_studies"
if not globals().get("__package__"):
    sys.path.insert(0, str(SIM_DIR.parent))

from simulation_studies import _runner
from simulation_studies._checkpoints import (
    atomic_output, atomic_write_json, read_checkpoint, results_lock,
)

HISTORY_DIR = SIM_DIR / "results"
OUTPUT_DIR = SIM_DIR / "dis_star_results"
STARTS = ("ppca", "standard_normal")
# The historical ESS kernel and the mean-only Gram product sum in different orders.
RE_ATOL, RE_RTOL = 1e-10, 1e-8


@dataclass
class _Pending:
    index: int
    sigma: np.ndarray
    X: np.ndarray | None  # None if the pair was already committed.


@dataclass
class _Job:
    folder: Path
    config: dict
    limit: int
    pairs: list[dict] = field(default_factory=list)
    environment: dict | None = None
    pending: _Pending | None = None

    @property
    def needs_fit(self):
        return len(self.pairs) < self.limit

    @property
    def run_id(self):
        return _digest(dict(config=self.config, environment=self.environment))


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _check_seed_offset(device, path):
    offset = device.get("jax_random_seed_offset") if isinstance(device, dict) else None
    current = jax.config.jax_random_seed_offset
    if type(offset) is not int or offset != current:
        raise ValueError(f"jax_random_seed_offset in {path} is {offset!r}, current value is {current}")


def _study(history, scenario):
    """Check both complete histories even for a run limited to a few pairs."""
    experiment = _runner.SCENARIOS[scenario]
    seeds = experiment.load_seeds()
    init_seeds = experiment.load_init_seeds(data_seeds=seeds)
    models, reference = {}, {}
    for start in STARTS:
        kwargs = _runner._model_kwargs(experiment, start, smoke=False)
        expected = _runner._configuration(scenario, kwargs, smoke=False, include_device=False)
        folder = history / f"experiment{scenario}_{start}_mgp"
        path = folder / "checkpoint.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Point --history-dir to the original results.")
        state = read_checkpoint(
            path, folder / "summary.json", expected, seeds,
            init_seeds=init_seeds if start == "standard_normal" else None,
        )
        device = state.get("device")
        if not isinstance(device, dict) or device.get("matmul_precision") != "highest":
            raise ValueError(f"Missing or incompatible device configuration in {path}")
        _check_seed_offset(device, path)
        models[start] = dict(**expected, device=device)
        rows = state["replications"]
        if len(rows) != len(seeds):
            raise ValueError(f"Expected all {len(seeds)} replications in {path}")
        errors = [rows[str(i)]["relative_covariance_error"] for i in range(len(seeds))]
        if any(type(e) not in (int, float) for e in errors):
            raise ValueError(f"Invalid historical RE in {path}")
        reference[start] = errors

    package = Path(_runner.mgp.__file__).resolve().parent
    if (package != (SIM_DIR.parent / "mgp").resolve()
            or Path(_runner.__file__).resolve().parent != SIM_DIR):
        raise ImportError("Start a fresh process using the mgp and simulation_studies in this checkout.")
    sources = [Path(experiment.__file__), SIM_DIR / "_common.py", SIM_DIR / "_runner.py",
               SIM_DIR / "run_dis_star.py", package / "_precision.py", package / "_spectral.py",
               *sorted((package / "_gs").glob("*.py"))]
    return dict(scenario=scenario, sampler_key="mgp", version=1, n=experiment.N, p=experiment.P,
                models=models, seeds=seeds, init_seeds=init_seeds, historical_re=reference,
                re_atol=RE_ATOL, re_rtol=RE_RTOL,
                source_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest())


@jax.jit
def _covariance_mean(B, sigma2):
    """Sum B_s B_s^T by concatenating the draws along the factor axis."""
    count, p, _ = B.shape
    rows = B.transpose(1, 0, 2).reshape(p, -1).astype(jnp.float64)
    noise = sigma2.astype(jnp.float64).sum(axis=0)
    return (rows @ rows.T + jnp.diag(noise)) / count


def _fit(config, i, start, X):
    init_seed = config["init_seeds"][i] if start == "standard_normal" else None
    draws = _runner._sample_chain(X, config["models"][start], config["seeds"][i], init_seed)
    # Cast before the product, as in ESS.py, and release this chain before the next fit.
    with jax.enable_x64(True):
        sigma = np.asarray(_covariance_mean(draws["B"], draws["sigma2"]))
    if sigma.dtype != np.float64 or not np.isfinite(sigma).all():
        raise ValueError(f"Invalid covariance for replication {i}, {start}")
    return sigma


def _distance(left, right, truth_norm):
    return float(np.linalg.norm(left - right, ord="fro") / truth_norm)


def _compare_re(sigma, truth, truth_norm, reference):
    error = _distance(sigma, truth, truth_norm)
    diff = abs(error - reference)
    return dict(relative_covariance_error=error, historical_re=reference, abs_diff=diff,
                matches=diff <= RE_ATOL + RE_RTOL * reference)


def _summary(job):
    values = [pair["dis_star"] for pair in job.pairs]
    checks = [pair[start] for pair in job.pairs for start in STARTS]
    return dict(scenario=job.config["scenario"], sampler_key="mgp",
                n_replications=len(values), dis_star_mean=float(np.mean(values)),
                dis_star_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                re_mismatches=sum(not c["matches"] for c in checks),
                max_abs_re_diff=max(c["abs_diff"] for c in checks))


def _save_checkpoint(job):
    payload = dict(config=job.config, environment=job.environment, replications=job.pairs)
    atomic_write_json(job.folder / "checkpoint.json", dict(payload, checksum=_digest(payload)))


def _save_pending(path, job, index, data_hash, sigma):
    meta = dict(run_id=job.run_id, rep_index=index, data_hash=data_hash,
                sigma_hash=_array_hash(sigma))
    with atomic_output(path) as stream:
        np.savez(stream, metadata=json.dumps(meta), checksum=_digest(meta), sigma=sigma)


def _build_truth(scenario):
    return getattr(_runner.SCENARIOS[scenario], f"build_scenario{scenario}_truth")()


def _load_pending(path, job):
    """A crash after committing a pair can leave the previous PPCA file in place."""
    config, count = job.config, len(job.pairs)
    try:
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            index = meta["rep_index"]
            sigma = saved["sigma"]
            p = config["p"]
            if (saved["checksum"].item() != _digest(meta) or meta["run_id"] != job.run_id
                    or type(index) is not int or meta["sigma_hash"] != _array_hash(sigma)
                    or index not in (count - 1, count) or not 0 <= index < len(config["seeds"])
                    or sigma.dtype != np.float64 or sigma.shape != (p, p)
                    or not np.isfinite(sigma).all()):
                raise ValueError("Wrong configuration, index or covariance")
            data_hash = meta["data_hash"]
    except (BadZipFile, EOFError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid PPCA checkpoint {path}: {exc}") from exc

    if index < count:
        return _Pending(index, sigma, None)
    # Validate every active half-pair before any scenario fits, including --check-only.
    scenario = config["scenario"]
    B, omega, _ = _build_truth(scenario)
    X = _runner.SCENARIOS[scenario].generate_dataset(config["seeds"][index], B, omega, n=config["n"])
    if _array_hash(X) != data_hash:
        raise ValueError(f"Regenerated dataset differs from {path}")
    return _Pending(index, sigma, X)


def _read_progress(job):
    folder, config = job.folder, job.config
    checkpoint = folder / "checkpoint.json"
    if not checkpoint.exists():
        if folder.exists() and any(p.name != ".DS_Store" and p.suffix != ".tmp"
                                   for p in folder.iterdir()):
            raise ValueError(f"Missing {checkpoint} in nonempty directory")
        return
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or state.pop("checksum", None) != _digest(state)
            or state.get("config") != config):
        raise ValueError(f"Incompatible or damaged {checkpoint}. Use another --output-dir.")
    job.environment = state["environment"]
    _check_seed_offset(job.environment, checkpoint)
    job.pairs = state["replications"]
    count = len(job.pairs)
    if count > len(config["seeds"]) or any(r["rep_index"] != i for i, r in enumerate(job.pairs)):
        raise ValueError(f"Invalid replication order in {checkpoint}")
    pending = folder / "ppca_pending.npz"
    if pending.exists():
        job.pending = _load_pending(pending, job)
    summary = folder / "summary.json"
    if summary.exists() and (count != len(config["seeds"]) or
                             json.loads(summary.read_text(encoding="utf-8")) != _summary(job)):
        raise ValueError(f"Summary disagrees with {checkpoint}")


def _run_group(job):
    folder, config = job.folder, job.config
    scenario = config["scenario"]
    experiment = _runner.SCENARIOS[scenario]
    pending = folder / "ppca_pending.npz"
    if not (folder / "checkpoint.json").exists():
        _save_checkpoint(job)
    if job.pending is not None and job.pending.index < len(job.pairs):
        pending.unlink()
        job.pending = None

    if job.needs_fit:
        B, omega, truth = _build_truth(scenario)
        truth_norm = float(np.linalg.norm(truth, ord="fro"))
        if not math.isfinite(truth_norm) or truth_norm <= 0:
            raise ValueError("Expected a finite nonzero population covariance")
    for i in range(len(job.pairs), job.limit):
        seed = config["seeds"][i]
        label = f"[{folder.name}] {i + 1}/{len(config['seeds'])}"
        if job.pending is not None:
            ppca, X = job.pending.sigma, job.pending.X
            job.pending = None
            print(f"{label} resuming after PPCA", flush=True)
        else:
            X = experiment.generate_dataset(seed, B, omega, n=config["n"])
            data_hash = _array_hash(X)
            print(f"{label} ppca", flush=True)
            ppca = _fit(config, i, "ppca", X)
            _save_pending(pending, job, i, data_hash, ppca)

        print(f"{label} standard_normal", flush=True)
        normal = _fit(config, i, "standard_normal", X)
        pair = dict(rep_index=i, seed=seed, init_seed=config["init_seeds"][i],
                    dis_star=_distance(ppca, normal, truth_norm))
        for start, sigma in zip(STARTS, (ppca, normal), strict=True):
            check = _compare_re(sigma, truth, truth_norm, config["historical_re"][start][i])
            pair[start] = check
            if not check["matches"]:
                print(f"{label} WARNING {start} RE differs from history: {check}", flush=True)
        job.pairs.append(pair)
        _save_checkpoint(job)
        pending.unlink()
        print(f"{label} Dis*={pair['dis_star']:.8f}", flush=True)

    if len(job.pairs) < len(config["seeds"]):
        return dict(n_completed=len(job.pairs))
    result = _summary(job)
    if not (folder / "summary.json").exists():
        atomic_write_json(folder / "summary.json", result)
    print(f"[{folder.name}] {result}", flush=True)
    return result


def run(history_dir=HISTORY_DIR, output_dir=OUTPUT_DIR, *, scenario=None, max_reps=None,
        check_only=False, allow_cpu=False):
    """Validate all selected scenarios before sampling any pairs."""
    history, output = Path(history_dir).resolve(), Path(output_dir).resolve()
    if scenario is not None and (type(scenario) is not int or scenario not in _runner.SCENARIOS):
        raise ValueError("Expected scenario 1 or 2")
    jobs = []
    for s in ((scenario,) if scenario else _runner.SCENARIOS):
        folder = (output / f"experiment{s}_mgp").resolve()
        if folder.is_relative_to(history) or folder.is_relative_to(HISTORY_DIR.resolve()):
            raise ValueError("--output-dir must be outside the historical results directory")
        config = _study(history, s)
        total = len(config["seeds"])
        limit = total if max_reps is None else max_reps
        if type(limit) is not int or not 1 <= limit <= total:
            raise ValueError(f"max_reps must be between 1 and {total}")
        jobs.append(_Job(folder, config, limit))

    with ExitStack() as stack, jax.default_matmul_precision("highest"):
        for job in jobs:
            if not check_only:
                stack.enter_context(results_lock(job.folder))
            _read_progress(job)
            pending = job.pending is not None and job.pending.index == len(job.pairs)
            print(f"[{job.folder.name}] {len(job.config['seeds'])} historical pairs validated, "
                  f"{len(job.pairs)} Dis* pairs complete" + (", PPCA saved" if pending else ""),
                  flush=True)
        if check_only:
            return {job.folder.name: len(job.pairs) for job in jobs}

        if any(job.needs_fit for job in jobs):
            environment = _runner._environment()
            if environment["platform"] != "gpu" and not allow_cpu:
                raise RuntimeError("Expected GPU. Pass --allow-cpu or set MGP_ALLOW_CPU=1 to override.")
            for job in jobs:
                if not job.needs_fit:
                    continue
                if job.environment is not None and job.environment != environment:
                    raise ValueError(f"Environment changed for {job.folder}. Use another --output-dir.")
                job.environment = environment
                if any(m["device"] != environment for m in job.config["models"].values()):
                    print(f"[{job.folder.name}] WARNING environment differs from historical runs. "
                          "Review per-chain RE checks.", flush=True)
        return {job.folder.name: _run_group(job) for job in jobs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history-dir", type=Path, default=HISTORY_DIR, help="Read-only results directory")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("MGP_DIS_STAR_DIR", OUTPUT_DIR),
                        help="Separate Dis* checkpoints (default %(default)s)")
    parser.add_argument("--scenario", type=int, choices=(1, 2))
    parser.add_argument("--max-reps", type=int, default=os.getenv("MGP_MAX_REPS") or None,
                        help="Process the first N pairs per selected scenario, including cached pairs")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs and checkpoints only")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("MGP_ALLOW_CPU") == "1")
    if argv is None and "__file__" not in globals():
        argv = []
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
