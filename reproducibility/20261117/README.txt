REPRODUCIBILITY SNAPSHOT 20261117
Likelihood-based inference for regression mixtures with component-specific response families
Samyajoy Pal, Dayasri Ravi, Rouven E. Haschka

SCOPE AND CONTENTS

This directory is the authoritative saved-result reproduction snapshot for the
current analysis. It regenerates five figures and the descriptive comparison
report without fitting models, expanding tuning grids, or submitting jobs.
Earlier result directories elsewhere in the repository are historical.

records/production/ contains the completed simulation/application summaries and
a public derivative of the original experiment manifest. records/followup/
contains aggregate homogeneous-mixture comparisons, retained-solution checks,
full Louis validation, native FlexMix scoring summaries, and status-only records
for all 210 external fitting attempts, including failures.

No individual outcomes, covariate matrices, participant identifiers, per-person
predictions or responsibilities, manuscript files, or raw checkpoints are included.
Fitted coefficients and aggregate support/score summaries are included. Data
access information is below. These records support saved-summary regeneration,
not a fresh independent replication of estimation or post-selection inference.

code/production/ contains 119 of the 121 source files inventoried by the original
experiment manifest, unchanged. The cluster submission wrapper and its associated
orchestration test are omitted; they contain site-specific infrastructure settings.
This snapshot does not claim to preserve all later checkpoint continuations or
runtime optimizations. code/analysis/ contains the two current regeneration scripts.
Do not substitute the repository's older top-level implementation for the frozen
production implementation when examining the source of these results.

MANIFEST.json records SHA-256 hashes (Secure Hash Algorithm, 256-bit) of every
published payload file, the corresponding input hash, and any transformation.
Paths in the public production manifest are generalized; its protocol, seeds,
raw-file hashes and scientific source hashes are unchanged. The homogeneous
comparison derivative omits an unused replication-level simulations list. Native
reference requests omit local file/runtime paths. External attempt files contain
only status, convergence, and eligibility fields. Public derivatives have new
hashes; they are not claimed to be byte-identical to the original records.

ENVIRONMENTS

Production: Python 3.13.12; NumPy 2.4.6; SciPy 1.17.1; pandas 3.0.3;
scikit-learn 1.8.0; statsmodels 0.14.6; joblib 1.5.3.
Saved-result regeneration: Python 3.12.3; NumPy 2.4.6; Matplotlib 3.11.0.
External reference: R 4.3.3 and FlexMix 2.3-21. R is not needed to regenerate
figures or the report from saved summaries. Numerical-library threads were one.

From this directory, with the regeneration packages installed:

  python verify_snapshot.py
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export MPLCONFIGDIR=/tmp/mixglm-mpl
  python code/analysis/experiments/paper_figures/make_completed_revision_figures.py \
    --data-root records/production --comparison-root records/followup --out regenerated
  python code/analysis/experiments/revision/make_reference_report.py records/followup

The figures are fig1.pdf through fig5.pdf in regenerated/. The report and its
comparison plot are written into records/followup/; they are generated outputs,
not inventoried input files. Exact PDF bytes can depend on fonts and library
versions. Numerical inputs and statistical definitions are preserved.

FIGURE AND RESULT MAP

fig1: family recovery, coefficient error, fixed-model coverage, inspired counts.
fig2: retained true and false slopes under the two penalty scales.
fig3: start-budget sensitivity and paired split-level predictive comparisons.
fig4: heterogeneous-versus-homogeneous held-out log-score comparisons.
fig5: RAND support frequencies (Supplementary Figure S1).

The primary simulation record is production_summary_20261112.json; application
scores, parameter/support summaries and start-budget comparisons are in
analysis_20261112.json. Homogeneous references use homogeneous_comparisons_v3.json;
native FlexMix comparisons use flexmix_review_native.json, not earlier unfloored
Poisson evaluations. cached_audit_v3.json separates primary, retained and mapped
candidate criteria. full_louis_validation.json records the 68 derivative checks.

The production comprises 6300 simulation tasks and 12 application tasks; it has
no application bootstrap. Fixed-model intervals are not post-selection intervals.
All five overlapping application splits are reported descriptively. Native
FlexMix comparisons are not equal-compute comparisons and do not isolate family
choice from regularization, support refitting and numerical search.

ORIGINAL DATA ACCESS

Parkinson's telemonitoring: UCI Machine Learning Repository,
https://doi.org/10.24432/C5ZS3N
Obtain parkinsons_updrs.data from that dataset's download.

RAND: camerondata package dataset randhealth, available through Rdatasets:
https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/randhealth.html
https://vincentarelbundock.github.io/Rdatasets/csv/camerondata/randhealth.csv
Source description: https://doi.org/10.1016/S0167-6296(02)00008-5

Respect the original providers' terms. The experiment's expected raw SHA-256
hashes are:
Parkinson: f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39
RAND: d493c2dec910f99ba632b359cfd4a1a1d578d3a1014befa8f4ef5c9b51dcd7fc
A download with different bytes must be checked before it is used as an exact
replacement. No individual-level data are redistributed in this snapshot.

REPEATING ESTIMATION

Repeating estimation is separate from the quick commands above. It requires the
original data and a recreated production environment. The scientific driver is
code/production/experiments/revision/run_experiment_suite.py; input preparation is
code/production/experiments/revision/prepare_revision_inputs.py. The public
manifest records candidate exclusions, tuning values, seeds, bounds, stopping
rules and planned tasks. Generalized input paths must be bound to local files
in a new manifest, retaining the archived derivative as the provenance record.
The full checkpoint tree, site scheduler configuration, and private input
matrices are not distributed. Therefore these files are not advertised as a
one-command restart of the original cluster computation. A fresh stochastic run
can differ numerically across libraries and execution schedules.

The journal submission consists of the article and its statistical supplementary
PDF. This repository is the code/results resource, not an additional journal
supplement. Manuscript sources are not distributed here.
