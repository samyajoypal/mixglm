# Reproducibility Guide

The authoritative code and saved-result snapshot for **Likelihood-based inference
for regression mixtures with component-specific response families** is
[`reproducibility/20261117/`](reproducibility/20261117/).
Its [instructions](reproducibility/20261117/README.txt) document data access,
computational environments, provenance, and the distinction between regenerating
saved summaries and repeating estimation.

## Regenerate Figures and Comparisons

With Python 3.12.3, NumPy 2.4.6, and Matplotlib 3.11.0 installed, run from the
repository root:

```bash
cd reproducibility/20261117
python verify_snapshot.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mixglm-mpl
python code/analysis/experiments/paper_figures/make_completed_revision_figures.py \
  --data-root records/production --comparison-root records/followup --out regenerated
python code/analysis/experiments/revision/make_reference_report.py records/followup
```

These commands produce `fig1.pdf` through `fig5.pdf`, a comparison report, and
an additional comparison plot. They fit no models and submit no cluster jobs.
All 210 external-reference attempt statuses, including failures, are retained.
The snapshot includes frozen production source and current regeneration scripts;
it excludes manuscript files and individual-level data.

## Original Data

- [Parkinson's telemonitoring, UCI](https://doi.org/10.24432/C5ZS3N): obtain
  `parkinsons_updrs.data` from the original dataset.
- [RAND health insurance data](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/randhealth.html):
  the `camerondata` dataset `randhealth`, distributed through Rdatasets.

The snapshot instructions provide download locations and expected raw-file hashes.
Readers should follow the original data providers' terms. Individual observations,
prepared input matrices, per-person fitted arrays, and manuscript sources are not
redistributed in the new snapshot. Fitted coefficients and aggregate numerical
summaries are included.

## Scope and Historical Records

The current production has 6300 simulation tasks and 12 application tasks, with
no application bootstrap. The earlier August directories, including
`experiments/paper_figures/csda_data/` and their figure/freezing scripts, are
historical and do **not** regenerate the current analysis. Their bootstrap records
must not be conflated with the present fixed-model coverage and split analyses.
The top-level implementation is also historical relative to the frozen source in
`reproducibility/20261117/code/production/`.

Fresh estimation requires the original data, the recorded software environment,
and local path configuration. The versioned snapshot preserves the statistical
protocol and scientific source provenance, but not the entire cluster checkpoint
tree or every continuation optimization. Regenerating saved summaries is not an
independent replication of the estimation experiments.
