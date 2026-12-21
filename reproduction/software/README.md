# Matched regression fits

These are the original three-program runs. For the current timing tables,
use [the single-core comparison](../paired_cpu/README.md). Only the full-data
RAND estimates and independent standard-error experiment are carried forward.

Run from the root of a clean copy of this project. The two commands below
only read the saved summaries and require Python and NumPy.

```sh
python -m reproduction.software.report
python -m reproduction.software.tables
```

The second command prints the original three-way summaries. Its keys are:

| Key | Contents |
|---|---|
| `main` | 13 grouped rows of matched fitting times and predictive log scores |
| `fixed`, `selection` | 45 testing settings and 16 selection or additional count settings |
| `overall`, `same` | Three-way matched comparisons and the subset with matching likelihoods |
| `external` | Number of independent standard-error checks and largest absolute error |
| `rand` | Full-sample estimates, joint standard errors, validation scores and training times |

The program order is MixGLM, gamlss.mx, gamlss2. Each setting uses ten
independent datasets, with one timed optimisation per program from a common
start per dataset. Times are medians over all matched datasets in a row.
Relative times are medians of within-dataset ratios (comparator/MixGLM),
not ratios of separately computed medians. Likelihood counts are the
numbers higher/lower for MixGLM, allowing an absolute tolerance of 0.0001.
Score differences are MixGLM minus comparator on independent tests. Use
only the common set of three successful fits for all performance measures.
The "same" subset additionally requires the range of all three recomputed
log likelihoods to be at most 0.0001. The input files are under
`reproduction/aggregates/software/`:

- grid.json: 610 records (10 independent training/test pairs per setting).
  The full regressions are fitted, not the bootstrap or support search.
  Cell 60 is the extra count sample size used in the retrospective comparison.
  Scalar and joint tests share their unrestricted data-generating models.
- external.json: 150 further samples, one starting attempt each. Numerical
  contrast standard errors obtained independently in R are compared at
  the accepted gamlss.mx estimates with analytical Louis standard errors.
- rand.json: full-sample summaries and sums of log scores and squared errors
  on five validation folds. Pool by observation, not by fold. Each CPU time
  is the median of five training fits, one per fold, excluding the separate
  full-sample fits.

## Refit from scratch

Use the Python dependencies described in the root README. The matched runs
used Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1, R 4.3.3, gamlss.mx
6.0-4, gamlss 5.5-6, gamlss.dist 6.1-12, numDeriv, jsonlite and gamlss2 0.1-0
([source used](https://github.com/gamlss-dev/gamlss2/tree/14b102a62d107f3169070e47b08e65698f6dd405)).
The latter also requires distributions3 >= 0.3.1. Install the R packages
in advance. These are local CPU experiments; exact times will vary.
Do not reuse scratch folders across different software builds or scripts.

```sh
export PYTHONPATH=.:src:reproduction/rand
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m reproduction.software.grid --workers 10
python -m reproduction.software.check_scores
python -m reproduction.software.simulation --workers 5
Rscript --vanilla reproduction/software/gamlss2.R
Rscript --vanilla reproduction/software/check_information.R
```

For RAND, first complete the four-predictor commands in the root README.
Keep the scratch directory private: intermediate files contain training
records. Then run:

```sh
python reproduction/rand/matched_cv.py
Rscript --vanilla reproduction/rand/gamlss2.R
```

The following commands replace the three local aggregate files with the
new measurements. Run them in a separate copy to preserve the published timings.

```sh
python -m reproduction.software.report --freeze grid
python -m reproduction.software.report --freeze external
python -m reproduction.software.report --freeze rand
python -m reproduction.software.report
python -m reproduction.software.tables
```

The grid uses up to ten seeds to obtain a common initialisation, never to
replace an inferior final likelihood. Native convergence and an independent
stationarity check are required. Fits are not screened for a positive
definite information matrix for the timing comparison. Errors, domain
violations and failed checks remain in the records. The test samples use
the training displacement and standardisation. Process CPU time (user plus
system) covers the MixGLM fitting call, the gamlss.mx outer loop including
weighted regressions or the gamlss2 optimiser. It excludes data preparation,
initialisation, package loading, prediction, independent checks and inference.
The matrix and support-search experiments use elapsed time instead.
