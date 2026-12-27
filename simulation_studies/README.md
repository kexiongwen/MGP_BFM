# Section 6.1 · MGP simulations

These four scripts run the fixed-truncation MGP Gibbs sampler on the two
synthetic scenarios in Section 6.1, each with PPCA and standard normal starts.
Each script fits 50 independent datasets and reports the MGP entries for
the covariance ESS, recovery error and runtime tables.
The [paired discrepancy script](#paired-initialization-discrepancy) computes
the two MGP discrepancy entries separately.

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

## Paired initialization discrepancy

[run_dis_star.py](run_dis_star.py) reruns both initializations on each
dataset to compute the Section 6.1 discrepancy

$$
\operatorname{Dis}^* =
\frac{\|\widehat\Sigma_{\mathrm{PPCA}}-\widehat\Sigma_{\mathrm{norm}}\|_F}
     {\|\Sigma^*\|_F}.
$$

The original checkpoints contain each chain's relative error. Computing the
distance between the estimates requires both posterior mean matrices.
The script reuses the original data and sampler seeds, float32 Gibbs settings
and 1,000 retained draws per run. It computes each mean in float64 by summing
the draw-wise loading products and residual variances. It skips ESS.

Start with the read-only check. It validates all 50 pairs per selected
scenario and any saved progress without running chains or writing files.

```bash
python simulation_studies/run_dis_star.py --check-only
```

On a fresh checkout, copy the original `results/` directory from the
benchmark host or pass its path with `--history-dir`. Each selected scenario
needs both `experiment{scenario}_{init}_mgp/checkpoint.json` files.
The script never updates the original checkpoints or summaries.

Before fitting any chain, the script runs the same checks as `--check-only`.
If a historical `summary.json` exists, its RE mean and sample SD must match
the first reported replications in the checkpoint (SD is zero for one
replication). For each unfinished pair, the script regenerates the dataset
and verifies its hash against `ppca_pending.npz` before reusing the PPCA fit.

Both runners record `jax_random_seed_offset`. The current value must match
both historical initializations and any saved Dis* progress. Older benchmark
files without this field are treated as having the JAX default of zero.

To run one full-length pair on a GPU, then resume both scenarios, use

```bash
python simulation_studies/run_dis_star.py --scenario 1 --max-reps 1
python simulation_studies/run_dis_star.py
```

`--max-reps` counts pairs from the beginning, including completed pairs.
The default is 50 per scenario. Set `--output-dir` or `MGP_DIS_STAR_DIR`
to keep progress on persistent storage. By default each scenario writes to
`simulation_studies/dis_star_results/experiment{scenario}_mgp/`.

- `ppca_pending.npz` holds the first covariance until the pair is committed.
  An interrupted second chain can resume from the saved PPCA result.
- `checkpoint.json` records each `dis_star`, the seeds and both RE checks.
  Keep the code, device and software versions fixed when resuming.
- `summary.json` appears after all 50 pairs. Report `dis_star_mean` and
  `dis_star_sd` (sample SD). Inspect `re_mismatches` and `max_abs_re_diff`
  first. A chain is flagged if its absolute RE difference exceeds
  $10^{-10}+10^{-8}\,\mathrm{RE}_{\mathrm{historical}}$. Check flagged
  pairs before combining the new values with the original tables.

The data design and covariance summaries follow
[SRSR_GS at 5f42109](https://github.com/kexiongwen/SRSR_GS/tree/5f42109e8a7472f10bc52383ed9a790a28786061/simulation_studies).
[ESS.py](ESS.py) is adapted from that revision. Both seed files are
unchanged. See the [GPL-2.0-only license](../LICENSE).
