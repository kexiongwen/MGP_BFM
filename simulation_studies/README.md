# Section 6.1 · MGP simulations

These four scripts run the fixed-truncation MGP Gibbs sampler on the two
synthetic scenarios in Section 6.1, each with PPCA and standard normal starts.
Each script fits 50 independent datasets and reports the MGP entries for
the covariance ESS, recovery error and runtime tables.

Run the commands below from the root of the **MGP_BFM** checkout. The study
uses the local `mgp` package and includes its own data generators, seeds and
diagnostic code. No other checkout or downloaded dataset is required.

## Quick check

Use Python 3.11 or newer. For a CPU check, install the two runtime dependencies
and run a short chain.

```bash
python -m pip install 'jax>=0.8.1' 'numpy>=1.26'
python simulation_studies/run_experiment1_ppca_mgp.py --smoke
```

`--smoke` runs one replication by default at the original dimensions and
$K=50$, with 24 sweeps, 8 discarded and every second draw retained. The
8 draws only check the workflow. They are unsuitable for inference or timing
comparisons. By default these files go under `simulation_studies/smoke_results/`.

## Run the four benchmarks

Use an NVIDIA Tesla T4 for comparable runtimes. On a Linux GPU host, the
requirements file selects the JAX CUDA 12 extra. Check the device before
launching the four scripts sequentially. In Colab, run each shell command
with a leading `!` from the checkout root.

```bash
python -m pip install -r simulation_studies/requirements.txt
python -c "import jax; print(jax.devices()[0].device_kind)"

python simulation_studies/run_experiment1_ppca_mgp.py
python simulation_studies/run_experiment1_standard_normal_mgp.py
python simulation_studies/run_experiment2_ppca_mgp.py
python simulation_studies/run_experiment2_standard_normal_mgp.py
```

The command line requires a GPU for full-length chains by default. It checks
the backend and records the device model. Use `--allow-cpu` for a full-length
CPU check. Keep timings from different devices separate.

## Resume or run a subset

For example, run the first two full-length chains, then resume through all 50.

```bash
python simulation_studies/run_experiment1_ppca_mgp.py --max-reps 2
python simulation_studies/run_experiment1_ppca_mgp.py
```

Each configuration writes to its own directory, for example
`simulation_studies/results/experiment1_ppca_mgp/`.

- `checkpoint.json` stores the configuration and per-chain metrics. Each
  completed replication updates it atomically. Restarting skips completed
  chains and reruns an interrupted chain from its seed. After validating an
  older checkpoint, the runner removes obsolete loading diagnostics and
  setup timings while preserving the completed chains' covariance results
  and sampling times.
- `summary.json` gives the aggregate for the requested prefix after it
  finishes. A shorter request prints its own summary and preserves any
  larger report. Both JSON files contain diagnostics only, so raw posterior
  draws are released after each replication.
- `--max-reps N` counts the first $N$ seeds, including cached runs.
  `--results-dir PATH` sets the exact directory for one configuration.
  Use a separate directory for each scenario, start and smoke or benchmark
  run. Use one writer per directory, especially on cloud storage.
- The equivalent environment variables are `MGP_MAX_REPS`, `MGP_RESULTS_DIR`
  and `MGP_ALLOW_CPU=1`. Command-line values take precedence.

Keep the same checkout, device and software environment across restarts.
The scripts check the saved configuration, including precision, JAX random
number settings and library versions, and validate all completed seeds
before continuing. To change settings, choose a fresh results directory.

## Design and initial states

Both scenarios use $n=100$ observations and five true factors.

| Scenario | Variables | Loadings | Residual variances |
| --- | ---: | --- | --- |
| 1 | 1,956 | Five blocks of 500 ones with stride 364 | All one |
| 2 | 1,000 | Each entry is uniform on $(0,1)$ with probability $1/3$ and zero otherwise | Uniform on $(0.1,1)$ |

Scenario 2 draws the truth once with seed 12. In each scenario, line $i$ of
[seed.txt](seed.txt) seeds both dataset $i$ and its Gibbs chain under both
starts. The standard normal start uses line $i$ of [init_seed.txt](init_seed.txt)
for the loading matrix and sets the residual variances to one. PPCA uses the
uncentered sample second moment and the fitted common noise variance.

Both starts initialize column precisions by matching the loading energies.
For common residual variance $v$, set
$\tau_h=(\sum_j B_{0,jh}^2/p+v/n)^{-1}$ and
$\delta_h=\tau_h/\tau_{h-1}$ with $\tau_0=1$. Local precisions are drawn
independently from their conditional Gamma law using the Gibbs seed.
See the [initialization formulas](../README.md#initialization).

The run fixes $K=50$ and uses the package defaults
$(\nu,a_1,a_2,a_\sigma,b_\sigma)=(3,2.1,3.1,1,0.3)$.
In particular, $a_1$ and $a_2$ remain fixed throughout each chain.
The sampler uses float32 with JAX matrix multiplication precision
`highest`, without centering or scaling.

## Read the results

Every full chain runs 20,000 sweeps, discards 10,000 and keeps every tenth
draw. The runner uses the 1,000 retained draws to compute covariance ESS
and relative recovery error. It also records the sampling time for all
20,000 sweeps.

Read the following fields from the `summary` object in `summary.json` after
checking `smoke` is false and `n_replications` is 50.

| Manuscript tables | Fields |
| --- | --- |
| 1 and 2, covariance ESS by scenario | `ess_nonzero_mean` and `ess_zero_mean` |
| 3, relative covariance error | `relative_covariance_error_mean` and `relative_covariance_error_sd` |
| 4, seconds for 20,000 sweeps | `sampling_sec_mean` and `sampling_sec_sd` |

For each draw, the covariance is $BB^\top+\mathrm{diag}(\sigma^2)$.
The relative Frobenius error compares the mean of these covariances to the
true covariance. The ESS calculation uses Geyer's single-chain initial
monotone sequence in float64, caps ESS at the retained draw count and omits
undefined traces. Each chain partitions upper-triangular entries, including
the diagonal, by whether the true entry is exactly zero. Each partition
reports the minimum, quartiles, median, maximum, mean and population SD.
The tables average each statistic across replications. Recovery error and
runtime use the mean and sample SD across replications.

`sampling_sec` includes synchronized burn-in and sampling kernels.
Initialization, ahead-of-time compilation, host transfers and checks, ESS
and file I/O are outside this timer.

The data design and covariance summaries follow
[SRSR_GS at 5f42109](https://github.com/kexiongwen/SRSR_GS/tree/5f42109e8a7472f10bc52383ed9a790a28786061/simulation_studies).
[ESS.py](ESS.py) is adapted from that revision. Both seed files are
unchanged. See the [GPL-2.0-only license](../LICENSE).
