# Paired software comparisons

## Rebuild from the saved results

From the repository root, with Python and NumPy, run:

```sh
python -m reproduction.paired_cpu.tables
```

This prints JSON without fitting models, using R or reading participant data.
It combines the [single-core records](../aggregates/software/single_core)
with the [independent information check](../aggregates/software/external.json)
and [full-data RAND estimates](../aggregates/software/rand.json). The root
rebuild writes the same output to `reproduction/generated/software.json`.

| Key | Contents |
|---|---|
| `by_family`, `main` | Numeric paired results and ten formatted comparison rows. A: Gaussian–Student t, B: Gamma–lognormal, C: Poisson–NB2. |
| `fixed`, `selection`, `count` | 45 test settings, 16 selection or additional count settings, and the 21 count comparisons with flexCountReg. |
| `diagnostics`, `inference` | Start failures, fit outcomes, overlapping information warnings and numbers with usable standard errors. |
| `overall`, `regular` | Paired summaries across settings, first for accepted fits and then requiring usable standard errors at both estimates. |
| `prediction` | Independent test scores for mixdistreg versus MixGLM, and counts passing brms diagnostics. |
| `rand` | Full-data estimates, validation scores pooled over 5,912 observations and median paired CPU ratios across five folds. |
| `external` | Independent numerical check of analytical standard errors at gamlss.mx estimates. |

The keys `gamlss`, `gamlss2`, `flex` and `count` denote gamlss.mx, gamlss2,
the custom FlexMix driver and flexCountReg. In `by_family`, `delta` is the
mean within-sample difference in test log score (MixGLM minus comparator);
`mcse` is the sample standard deviation of these differences divided by
the square root of the matched count. Use family-specific scores rather
than comparing densities and probability masses across response types.
The [separate RAND information benchmark](../aggregates/rand/joint.json)
reports 15 elapsed times in milliseconds per method under `raw_ms` and
the corresponding summaries under `milliseconds`.

The CPU and RAND summaries exclude individual records. Each comparator
has its own set of matched fits. In the main rows, the first ratio uses all
accepted pairs, the second uses only pairs with log likelihoods within
0.0001, and the triplet counts higher, tied and lower likelihoods for MixGLM.
The regularity sensitivity analysis also requires a usable standard error
at both estimates, computed by the same analytical information routine.
Do not mix the original unpinned grid with these measurements.

## Refit on Slurm

Run from the repository root in an isolated Linux workspace. The scripts assume
the RPTU module names, one hardware thread per core, Slurm accounting and the R
and Python versions in the recorded job metadata. Create private directories
`logs`, `Rlib`, `home` and `downloads` and a Python 3.12 environment `venv`.
Use the setup array (0: Python dependencies from requirements.txt, 1: GAMLSS
and FlexMix, 2: flexCountReg, 3: brms). Verify package versions before comparing
with a previous run. For RAND provide the original verified RAND input under
`scratch/revision_raw_20261026/randhealth.csv` (see the [data instructions](../../README.md#applications)).
No raw records belong in Git. The reference job used Python 3.12.13,
NumPy 2.5.5, SciPy 1.18.1 and R 4.6.2. See the [R versions](../aggregates/software/single_core/cpu/R.json)
and [gamlss2 source](https://github.com/gamlss-dev/gamlss2/tree/14b102a62d107f3169070e47b08e65698f6dd405).
The setup scripts use package repositories, not a frozen environment.
For a refit on a different cluster, adapt the account, module names and
partitions; the timers rely on the indicated package internals.

```bash
sbatch --array=0-3 reproduction/paired_cpu/setup.sbatch
# After successful setup:
sbatch --export=ALL,INCLUDE_RAND=1 reproduction/paired_cpu/run.sbatch
```

Omit INCLUDE_RAND for simulations alone. A timing job uses one single-CPU
allocation. Each Python worker reads its Slurm CPU ID, checks the Linux topology
and pins itself; R inherits and checks the singleton affinity. The RAND step
runs only after the simulation finishes. Verify the recorded allocation with
scontrol and the physical placement on the node. Binding is not node exclusivity.
Never combine different jobs for a speed ratio. Old unpinned runs, incomplete
runs, diagnostic pilots and superseded jobs are ineligible.

## Measurements

Use the original 61 model settings and ten independent training samples in each.
The first three extra fits warm the optimisers and are excluded. The shared
gamlss.mx start is extracted before the first outer update. We check the
component parameters or corresponding posterior membership probabilities
(tolerance 1e-8), then run each applicable program once per sample in a seeded
random order. The CPU clock is process user plus system time. Loading programs,
generating data, finding starting values, external diagnostics and test scores
are outside these timers.

- MixGLM: the complete warm-start fitting call.
- gamlss.mx: the outer EM loop including the weighted component fits.
- gamlss2: the RS optimiser.
- flexCountReg 1.0.0: the single supplied start, EM and likelihood polishing,
  excluding the unused pooled initialiser and final covariance extraction.
  Only Poisson-NB2 is applicable.
- FlexMix: a **custom** two-family driver using weighted GAMLSS component fits.
  Time covers the flexmix call including formula setup. This is not a native
  heterogeneous GLM driver. Report it separately and describe this difference.

In RAND use the five original folds, identical initial values within fold and
the prespecified original stopping rules for the two GAMLSS programs and
MixGLM. Order is fixed: gamlss.mx, MixGLM, gamlss2, flexCountReg, custom
FlexMix. The latter two take Poisson first. The reordering is reversed before
checking likelihood and scoring. Do not mix full-data estimates with fold times.

Within a matched set, require reported convergence, agreement of normalised
likelihood conventions (total log likelihood within 1e-4) and the original
stationarity screen. Report the planned and valid counts for each program
as well as the matched denominator. Summarise CPU seconds by their median
and speedups by the median of within-sample ratios, not a ratio of medians.
Keep three-program and pairwise denominators distinct.

## Prediction only

```bash
sbatch reproduction/paired_cpu/predict.sbatch brms
sbatch reproduction/paired_cpu/setup_mixdistreg.sbatch
# After successful installation and smoke tests:
sbatch reproduction/paired_cpu/predict.sbatch mixdistreg
```

These separate jobs have no timing comparisons. Use the same ten training
samples (n=500, h=0) per family pair and their respective 1,000 test cases.
brms uses four serial chains, 1,000 warm-up and 1,000 retained draws per chain,
independent normal(0,2.5) slope priors and otherwise package defaults. The
Student degrees of freedom may exceed one rather than two. Record divergences,
tree depth hits, maximum R-hat and minimum bulk/tail effective sample sizes.
A predictive comparison requires no divergences or tree depth hits, R-hat at
most 1.01 and both effective sample sizes at least 400. Report diagnostic
failures, not just successful samples.

mixdistreg uses a fixed Adam learning rate of 0.01, batches of 64, 500 epochs,
no validation split, constant mixing proportions and separate regressions.
This measures a particular training protocol, not optimal performance.
The three-epoch compatibility test is excluded. The adapter omits a retired
Poisson constructor keyword, and checks count log masses against R. The NB
log odds have a free intercept and constant size, so the log mean is linear.
Finite predictive scores do not certify likelihood stationarity.

## Audit

```bash
python -m reproduction.paired_cpu.audit cpu-JOB --rand rand-JOB --brms pred-BAYES --md pred-TF
```

Use the same JOB for both timing paths. Prediction inputs are optional.
Only job metadata and summary.json are needed for the timing audit. For each
prediction job provide study/*/task.json and brms.json or md.json, without
training or test CSV files. Investigate program errors before interpreting any
numerical advantage.

To rebuild tables from a fresh set of four jobs without changing the saved
results, substitute the actual directory names below. The archive step checks
the jobs and copies summaries only. It refuses to overwrite different records.

```sh
python -m reproduction.paired_cpu.tables --single-core scratch/new-comparisons \
  --freeze cpu-JOB rand-JOB pred-TF pred-BAYES
python -m reproduction.paired_cpu.tables --single-core scratch/new-comparisons
```

The original full-sample RAND and independent numerical checks remain separate
inputs. See [the corresponding refit instructions](../software/README.md).
