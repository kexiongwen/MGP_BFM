"""Run one Section 6.1 MGP experiment with the SRSR_GS covariance ESS rules."""

import argparse
import os
from pathlib import Path

import jax
import jaxlib
import numpy as np

import mgp
from mgp._gs import GS_MGP
from . import experiment1, experiment2
from ._checkpoints import atomic_write_json, check_metrics, load_replications, results_lock

SIM_DIR = Path(__file__).resolve().parent
SCENARIOS = {1: experiment1, 2: experiment2}
INIT_TITLES = {"ppca": "PPCA", "standard_normal": "Standard normal"}


def _model_kwargs(experiment, init_method, smoke):
    kwargs = dict(
        K=experiment.K_TRUNC, nu=3.0, a1=2.1, a2=3.1, a_sigma=1.0, b_sigma=0.3,
        center=False, standardize=False, precision="float32", init_method=init_method,
        n_iter=experiment.N_ITER, burn_in=experiment.BURN_IN, thin=experiment.THIN,
        graph=False, verbose=False,
    )
    if smoke:
        # Retain the actual problem dimensions, truth and initializations.
        kwargs.update(n_iter=24, burn_in=8, thin=2)
    return kwargs


def _environment():
    device = jax.devices()[0]
    return dict(
        platform=device.platform, device_kind=device.device_kind,
        matmul_precision=str(jax.config.jax_default_matmul_precision),
        prng_impl=jax.config.jax_default_prng_impl,
        jax_random_seed_offset=jax.config.jax_random_seed_offset,
        threefry_partitionable=jax.config.jax_threefry_partitionable,
        jax_version=jax.__version__, jaxlib_version=jaxlib.__version__,
        numpy_version=np.__version__, mgp_version=mgp.__version__,
    )


def _configuration(scenario, kwargs, smoke, *, include_device=True):
    experiment = SCENARIOS[scenario]
    method = kwargs["init_method"]
    config = dict(
        scenario=scenario, n=experiment.N, p=experiment.P, k_true=experiment.K_TRUE,
        init_title=INIT_TITLES[method], init_key=method, init_method=method,
        sampler_title="MGP", sampler_key="mgp", hyperparameters=kwargs,
        shrinkage_init="column_energy_plus_v_over_n_conditional_phi",
        reference="SRSR_GS@5f42109", smoke=smoke,
        n_keep=(kwargs["n_iter"] - kwargs["burn_in"]) // kwargs["thin"],
    )
    if include_device:
        config["device"] = _environment()
    if scenario == 2:
        config["truth_seed"] = experiment.TRUTH_SEED
    if method == "ppca":
        config["ppca_q_rule"] = "min(K, r - 1)"
    else:
        config["init_seed_source"] = "init_seed.txt"
    return config


def _sample(X, *, precision, center, standardize, **kwargs):
    """Use the Gibbs driver directly to skip the estimator's loading point estimates."""
    if center or standardize:
        raise ValueError("The Section 6.1 sampler expects uncentered, unscaled observations")
    previous = mgp.get_precision()
    try:
        if precision != previous:
            mgp.set_precision(precision)
        return GS_MGP(np.asarray(X, dtype=precision), **kwargs)
    finally:
        if precision != previous:
            mgp.set_precision(previous)


def _sample_chain(X, config, seed, init_seed):
    """Use the same sampling path and retained-draw checks for both studies."""
    options = {} if init_seed is None else {"init_seed": init_seed}
    draws = _sample(X, **config["hyperparameters"], seed=seed, **options)
    B, sigma2 = draws["B"], draws["sigma2"]
    shape = (config["n_keep"], config["p"], config["hyperparameters"]["K"])
    if (B.shape != shape or sigma2.shape != shape[:2]
            or B.dtype != np.float32 or sigma2.dtype != np.float32):
        raise ValueError("Unexpected number, shape or precision of retained draws")
    return draws


def _replication(experiment, config, i, seed, init_seed, truth, norm, plan):
    B_true, omega_true, sigma_true = truth
    X = experiment.generate_dataset(seed, B_true, omega_true, n=experiment.N)
    draws = _sample_chain(X, config, seed, init_seed)
    metrics = experiment.compute_replication_metrics(
        draws["B"], draws["sigma2"], draws["sampling_sec"], sigma_true,
        sigma_true_norm=norm, upper_masks=plan,
    )
    metrics.update(rep_index=i, seed=seed)
    if init_seed is not None:
        metrics["init_seed"] = init_seed
    check_metrics(metrics)
    return metrics


def run(scenario, init_method, results_dir, max_reps=None, *, smoke=False):
    """Run or resume the first max_reps seeds. The CLI handles the GPU check."""
    experiment = SCENARIOS[scenario]
    n = experiment.N_REPLICATIONS
    if max_reps is None:
        max_reps = 1 if smoke else n
    if isinstance(max_reps, bool) or not isinstance(max_reps, int) or not 1 <= max_reps <= n:
        raise ValueError(f"max_reps must be an integer between 1 and {n}")
    seeds = experiment.load_seeds()
    init_seeds = (experiment.load_init_seeds(data_seeds=seeds)
                  if init_method == "standard_normal" else None)
    kwargs = _model_kwargs(experiment, init_method, smoke)
    results_dir = Path(results_dir)
    checkpoint = results_dir / "checkpoint.json"
    output = results_dir / "summary.json"
    with results_lock(results_dir), jax.default_matmul_precision("highest"):
        config = _configuration(scenario, kwargs, smoke)
        completed = load_replications(checkpoint, output, config, seeds, init_seeds=init_seeds)
        label = f"Scenario {scenario} | {config['init_title']} | MGP"
        if smoke:
            label += " | SMOKE"
        print(f"{label} | {config['device']['device_kind']} | {results_dir}", flush=True)
        plan = None
        for i in range(max_reps):
            key = str(i)
            if key in completed:
                print(f"Rep {i+1}/{max_reps} already cached.", flush=True)
                continue
            if plan is None:
                truth = (experiment1.build_scenario1_truth() if scenario == 1
                         else experiment2.build_scenario2_truth())
                norm = float(np.linalg.norm(truth[2], ord="fro"))
                plan = experiment.prepare_covariance(truth[2], config["n_keep"])
            init_seed = init_seeds[i] if init_seeds is not None else None
            row = _replication(experiment, config, i, seeds[i], init_seed, truth, norm, plan)
            completed[key] = row
            atomic_write_json(checkpoint, dict(**config, replications=completed))
            print(
                f"Rep {i+1}/{max_reps} | seed={seeds[i]} | "
                f"err={row['relative_covariance_error']:.4f} | "
                f"medESS(nz/z)={row['ess_nonzero']['median']:.0f}/{row['ess_zero']['median']:.0f} | "
                f"sampling={row['sampling_sec']:.2f}s", flush=True,
            )

        rows = [completed[str(i)] for i in range(max_reps)]
        summary = experiment.average_metrics_across_replications(rows)
        payload = dict(**config, n_replications=max_reps, summary=summary)
        # A request for a shorter prefix must never truncate an existing larger report.
        if max_reps == len(completed):
            atomic_write_json(output, payload)
    print(experiment.format_metrics_summary(label, summary), flush=True)
    return payload


def main(scenario, init_method, argv=None):
    parser = argparse.ArgumentParser(description=f"Section 6.1 | Scenario {scenario} | {init_method} | MGP")
    parser.add_argument("--max-reps", type=int, default=os.getenv("MGP_MAX_REPS") or None,
                        help="run the first N replications, counting cached results")
    parser.add_argument("--results-dir", type=Path, default=os.getenv("MGP_RESULTS_DIR") or None,
                        help="directory for this one scenario and initialization")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("MGP_ALLOW_CPU") == "1",
                        help="allow a full-length run on CPU")
    parser.add_argument("--smoke", action="store_true",
                        help="check the pipeline with 24 sweeps and one replication by default")
    args = parser.parse_args(argv)
    if not (args.smoke or args.allow_cpu) and jax.default_backend() != "gpu":
        parser.error("GPU expected for the benchmark. Use --smoke to test or --allow-cpu for CPU.")
    parent = "smoke_results" if args.smoke else "results"
    path = args.results_dir or SIM_DIR / parent / f"experiment{scenario}_{init_method}_mgp"
    return run(scenario, init_method, path, args.max_reps, smoke=args.smoke)
