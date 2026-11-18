"""Run 50 deterministic CAVI replicates of the examples/demo1.ipynb design."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mgp import CaviMGP

SEEDS_PATH = ROOT / "random_seeds.txt"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RUNS_PATH = RESULTS_DIR / "demo1_cavi_runs.csv"
SUMMARY_PATH = RESULTS_DIR / "demo1_cavi_summary.csv"

N = 100
P = 1956
R = 5
THRESHOLD = 1e-2
METRICS = ("fdr", "fndr", "n_active", "frobenius_error")
EXPERIMENT_CONFIG = {
    "data": {
        "n": N,
        "p": P,
        "r": R,
        "block_start": 364,
        "block_size": 500,
        "random_state": "numpy.random.RandomState",
    },
    "model": {
        "K": 50,
        "nu": 3.0,
        "a1": 2.1,
        "a2": 3.1,
        "a_sigma": 1.0,
        "b_sigma": 1.0,
        "center": True,
        "standardize": False,
        "precision": "float64",
        "max_iter": 1000,
        "tol": 1e-1,
        "verbose": False,
    },
    "metrics": {
        "covariance": "Sigma_mean_",
        "threshold": THRESHOLD,
        "include_diagonal": False,
        "factor_method": "credible",
        "factor_level": 0.95,
        "use_aligned": False,
        "frobenius": "absolute",
    },
}
CONFIG_JSON = json.dumps(EXPERIMENT_CONFIG, sort_keys=True)
RUN_FIELDS = (
    "seed",
    "status",
    "fdr",
    "fndr",
    "n_active",
    "frobenius_error",
    "tp",
    "fp",
    "fn",
    "tn",
    "converged",
    "stop_reason",
    "n_iter",
    "compile_sec",
    "runtime_sec",
    "fit_wall_sec",
    "wall_sec",
    "final_elbo",
    "error",
    "config_json",
)


def read_seeds(path=SEEDS_PATH):
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    values = [line for line in lines if line]
    try:
        seeds = [int(value) for value in values]
    except ValueError as exc:
        raise ValueError(f"every nonblank seed line must be an integer: {exc}") from exc
    if len(seeds) != 50:
        raise ValueError(f"expected exactly 50 seeds, got {len(seeds)}")
    if len(set(seeds)) != 50:
        raise ValueError("seed values must be unique")
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        raise ValueError("seeds must be in [0, 2**32 - 1]")
    return seeds


def true_covariance():
    B_0 = np.zeros((P, R))
    for j in range(R):
        B_0[364 * j:364 * j + 500, j] = 1.0
    return B_0 @ B_0.T + np.eye(P)


def empty_row(seed):
    row = {field: "" for field in RUN_FIELDS}
    row.update({"seed": seed, "config_json": CONFIG_JSON})
    return row


def run_one(seed, Sigma_true):
    row = empty_row(seed)
    start = time.perf_counter()
    try:
        rng = np.random.RandomState(seed)
        X = rng.multivariate_normal(np.zeros(P), Sigma_true, N)
        if X.shape != (N, P) or not np.isfinite(X).all():
            raise ValueError(f"invalid simulated data: shape={X.shape}")

        fit_start = time.perf_counter()
        vi = CaviMGP(**EXPERIMENT_CONFIG["model"]).fit(X)
        fit_wall = time.perf_counter() - fit_start
        if vi.Sigma_mean_.shape != (P, P):
            raise ValueError(f"unexpected Sigma_mean_ shape: {vi.Sigma_mean_.shape}")

        support = vi.covariance_sparsity_metrics(
            Sigma_true,
            threshold=THRESHOLD,
            include_diagonal=False,
        )
        n_active = vi.n_factors(
            method="credible",
            level=0.95,
            use_aligned=False,
        )
        frobenius = float(np.linalg.norm(vi.Sigma_mean_ - Sigma_true, ord="fro"))
        values = {
            "fdr": float(support["fdr"]),
            "fndr": float(support["fndr"]),
            "n_active": int(n_active),
            "frobenius_error": frobenius,
        }
        for name, value in values.items():
            if not np.isfinite(value):
                raise FloatingPointError(f"non-finite summary metric: {name}={value}")

        row.update(values)
        row.update({
            "tp": int(support["tp"]),
            "fp": int(support["fp"]),
            "fn": int(support["fn"]),
            "tn": int(support["tn"]),
            "converged": bool(vi.converged_),
            "stop_reason": str(vi.stop_reason_),
            "n_iter": int(vi.n_iter_),
            "compile_sec": float(vi.compile_sec_),
            "runtime_sec": float(vi.runtime_sec_),
            "fit_wall_sec": fit_wall,
            "final_elbo": float(vi.elbo_[-1]),
            "status": "success",
        })
    except Exception as exc:
        row.update({
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        })
    row["wall_sec"] = time.perf_counter() - start
    return row


def read_existing(path, seeds):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != RUN_FIELDS:
            raise ValueError(f"unexpected columns in existing runs file: {reader.fieldnames}")
        rows = {}
        for row in reader:
            seed = int(row["seed"])
            if seed not in seeds:
                raise ValueError(f"existing runs file contains an unknown seed: {seed}")
            if seed in rows:
                raise ValueError(f"existing runs file contains duplicate seed: {seed}")
            if row["config_json"] != CONFIG_JSON:
                raise ValueError(
                    "existing runs file uses a different configuration; "
                    "move it aside before starting a new experiment"
                )
            if row["status"] not in ("success", "error"):
                raise ValueError(f"invalid status for seed {seed}: {row['status']}")
            rows[seed] = row
    return rows


def atomic_csv_write(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def save_runs(rows, seeds):
    atomic_csv_write(RUNS_PATH, [rows[seed] for seed in seeds if seed in rows], RUN_FIELDS)


def summarize(rows, seeds):
    if any(seed not in rows or rows[seed]["status"] != "success" for seed in seeds):
        return None
    summary = []
    for metric in METRICS:
        values = np.asarray([float(rows[seed][metric]) for seed in seeds])
        if not np.isfinite(values).all():
            return None
        summary.append({
            "metric": metric,
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "n": len(seeds),
        })
    return summary


def print_summary(summary):
    print("\n50-run summary (sample standard deviation, ddof=1)")
    print(f"{'metric':<20} {'mean':>16} {'std':>16} {'n':>4}")
    for row in summary:
        print(f"{row['metric']:<20} {row['mean']:>16.8f} {row['std']:>16.8f} {row['n']:>4d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-runs",
        type=int,
        default=50,
        help="run only the first N seeds (use 1 for the full-parameter validation run)",
    )
    args = parser.parse_args()
    if not 1 <= args.max_runs <= 50:
        parser.error("--max-runs must be in [1, 50]")

    seeds = read_seeds()
    selected = seeds[:args.max_runs]
    Sigma_true = true_covariance()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_existing(RUNS_PATH, set(seeds))

    for index, seed in enumerate(selected, start=1):
        if seed in rows and rows[seed]["status"] == "success":
            print(f"[{index}/{len(selected)}] seed={seed}: reusing saved success", flush=True)
            continue
        print(f"[{index}/{len(selected)}] seed={seed}: running CAVI", flush=True)
        rows[seed] = run_one(seed, Sigma_true)
        save_runs(rows, seeds)
        result = rows[seed]
        if result["status"] == "success":
            print(
                f"  success: converged={result['converged']} "
                f"stop={result['stop_reason']} n_iter={result['n_iter']} "
                f"FDR={float(result['fdr']):.6g} "
                f"FNDR={float(result['fndr']):.6g} "
                f"n_active={result['n_active']} "
                f"Frobenius={float(result['frobenius_error']):.6g}",
                flush=True,
            )
        else:
            print(f"  error: {result['error']}", flush=True)

    if args.max_runs < 50:
        failures = [seed for seed in selected if rows.get(seed, {}).get("status") != "success"]
        if failures:
            print(f"validation failed for seeds: {failures}")
            return 1
        print(f"validation passed for the first {len(selected)} seed(s); no complete summary generated")
        return 0

    summary = summarize(rows, seeds)
    if summary is None:
        SUMMARY_PATH.unlink(missing_ok=True)
        failures = [seed for seed in seeds if rows.get(seed, {}).get("status") != "success"]
        print(f"experiment incomplete; no summary generated. Unsuccessful seeds: {failures}")
        return 1

    atomic_csv_write(SUMMARY_PATH, summary, ("metric", "mean", "std", "n"))
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
