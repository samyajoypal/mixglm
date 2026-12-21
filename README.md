# MixGLM

Likelihood-based inference and hypothesis testing for regression mixtures with
component-specific response families.

The [Python package](src/mixglm) fits mixtures with constant mixing proportions.
The [inference module](src/mixglm/inference) computes joint observed information
using Louis' identity and tests linear restrictions. The [family guide](docs/analytical_family_library.md)
lists the 32 analytical specifications, link conventions, numerical limitations
and three additional numerical specifications. The availability of derivatives
does not guarantee identifiability. Fixed-model tests do not account for
selection of families or predictors.

## Quick start

Use Python 3.12 from the repository root on Linux. For the package alone,
install with `python -m pip install .`. For the study and tests:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests
python reproduction/build_exhibits.py
```

The last command checks study counts, derivative comparisons, timing
settings and weighted prediction contrasts. It writes four figures,
`benchmarks.json`, `rows.json` (15 numerical table blocks) and `software.json`
to `reproduction/generated/`. No original records, manuscript files, R
installation or cluster access are needed for this step. It does not refit
models or reconstruct every hand-set table.

[Aggregate results](reproduction/aggregates) include six simulation summaries,
48 timing settings, 138 derivative checks and paired timings, the matched
software comparison and application summaries. The retrospective comparison
of complete and observed information includes 1,500 paired simulation
statistics in `joint/missing.json`. Its original fitted models are not included.
Individual observations, per-person predictions,
simulation checkpoints and manuscript files are not distributed. Computing
times depend on hardware and numerical libraries.

The [software comparisons](reproduction/paired_cpu/README.md) cover MixGLM,
gamlss.mx, gamlss2 and a custom FlexMix driver in 61 simulation settings
and five RAND training folds. flexCountReg is included for counts. Separate
prediction comparisons use mixdistreg and brms. Run
`python -m reproduction.paired_cpu.tables` for the current numerical results.
The [original three-program experiments](reproduction/software/README.md)
provide the full-sample RAND estimates and the independent standard-error check.

## Repeating the experiments

[Study code](experiments/revision/inference_study) contains the generators,
optimisation routines, test calibration, support search and reports. The
included protocols and scheduler files are inputs to source verification.
Scheduler account, paths, partitions and resources are site-specific: use
your own environment. The commands below require no scheduler.

| Study | Module | Arguments after action | Shard indices | Samples |
|---|---|---|---:|---:|
| Scalar, Gaussian and Student t | run | records focus | 0-89 | 9,000 |
| Scalar, positive and count | run | records extension | 0-119 | 18,000 |
| Joint, Gaussian and Student t | bootstrap_validation | records/joint | 0-119 | 9,000 |
| Joint, Gamma and lognormal | pair_study | records gamma_lognormal | 0-149 | 9,000 |
| Joint, Poisson and NB2 | pair_study | records poisson_nb2 | 0-149 | 9,000 |
| Paired support search | selection_study | records | 0-249 | 7,500 |

Freeze once, run each index once, then report. For example, the following
commands freeze the scalar study and execute only its first shard:

```sh
study=experiments.revision.inference_study
python -m "$study.run" freeze records focus
python -m "$study.run" run records focus --index 0
```

After all shards, use `python -m "$study.report" records focus records/focus-summary.json`
or the analogous command for extension. For the other four studies, use the
listed module with the actions `freeze`, `run` (add `--index N`) and `report`
in that order. Keep the environment and sources fixed after freezing. A full
run is expensive: the three joint experiments each use 499 draws per sample.

Check the analytical derivatives with
`python experiments/revision/validate_analytical_pairs.py scratch/pairs.json`
after creating `scratch/`. The row-wise comparison is
`python experiments/revision/benchmark_louis_pairs.py scratch/pairs_timing.json`.
For a new timing run, install CPU JAX 0.6.2
and run `python experiments/revision/benchmark_joint_information.py scratch/timings`.
The original benchmark used Python 3.12.13, NumPy 2.2.6 and SciPy 1.15.3.
The reported comparisons separate first-call costs from repeated evaluations.

## Applications

Obtain [RAND](https://vincentarelbundock.github.io/Rdatasets/csv/camerondata/randhealth.csv)
as `scratch/revision_raw_20261026/randhealth.csv`. The loader checks the
original file digest. For [NHANES 2017-2018](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017),
place the six SAS transport files DEMO_J, GHB_J, BMX_J, BPX_J, BIOPRO_J and
CBC_J in `scratch/revision_local_20261219/`, named DEMO.xpt, GHB.xpt,
BMX.xpt, BPX.xpt, BIOPRO.xpt and CBC.xpt. Run from a fresh checkout.

```sh
python reproduction/applications.py check
```

This checks both inputs and reconstructs the one RAND task definition
needed by the original reader. To **refit**, run the following in sequence.
The survey stage restricts the original screening schedule to NHANES and
freezes the comparison before evaluating the reserved units.

```sh
app=experiments.revision.local_pilots
root=scratch/revision_local_20261219
python reproduction/applications.py survey --workers 4
python -m "$app.count_runner" "$root" --workers 4
for name in rand nhanes; do
    python -m "$app.application_validation" "$root" "$name"
    python -m "$app.application_inference" "$root" "$name"
done
python -m "$app.application_diagnostics" "$root"
python -m "$app.application_export" "$root" scratch/application_results.json
```

The [application protocol](experiments/revision/local_pilots/APPLICATIONS.md)
distinguishes internal RAND validation from the NHANES reserved sample.
The [matched RAND comparison](reproduction/rand) uses a separate,
four-predictor design. With R, gamlss.mx 6.0-4, jsonlite and numDeriv installed:

```sh
python reproduction/applications.py rand-input
r=reproduction/rand
python "$r/inputs.py"
Rscript "$r/fit_gamlss.R"
python "$r/fit.py"
RAND_CYCLES=2000 Rscript "$r/fit_gamlss.R"
python "$r/extended.py"
python "$r/sensitivity.py"
Rscript "$r/verify.R"
python "$r/benchmark.py"
python "$r/check_joint.py"
```

These commands write to `scratch/rand_matched_20261218/`, not to the
published summaries. The earlier public analysis is preserved in
[Git history](https://github.com/samyajoypal/mixglm/tree/5af0e37c74d5caa57acd1ed96f01119cc54f2be7);
its models and results are not inputs to this study.
