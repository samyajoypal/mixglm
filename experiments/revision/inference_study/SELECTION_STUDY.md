# Paired variable selection study, 18 December 2026

Version profile-selection-20261218-v1. This protocol precedes the
production run. None of the development or validation samples enters
the analysis. The target is support recovery given two specified
families, not simultaneous family and support selection, inference
after selection or superiority over external software.

## Design and estimands

Use the Gaussian and Student t, Gamma and lognormal, and Poisson and
NB2 pairs in that order within each model. For each pair use 500
independently seeded samples at each of the following five settings:
the original design at n = 500 and 1,000, the balanced design at the
same sizes and a balanced design with an intercept-only second component
at n = 1,000. Total: 7,500 datasets. Use the existing original generator
and frozen balanced_design.json without recalibration. The original
support has disjoint sets of four active slopes per component. The
balanced support has four per component with two shared predictors.
The control retains the second component and removes only its slopes.
Standardise on the realised sample. Keep the intercepts unpenalised.

The primary endpoint is exact family-labelled recovery of all 38 binary
slope indicators per planned sample. Count a missing decision as no
success, also report availability, conditional rates, Wilson intervals
and bounds from missing decisions. Report each cell separately. Compare
the new and previous searches at unchanged BIC, then compare EBIC with
BIC on the same profile candidates. Report both rankings in every cell.
For each paired contrast report the difference per planned sample and
the complete-pair difference, Monte Carlo standard errors and numbers
corrected and lost. Secondary endpoints are sensitivity overall and
by component, mean false discovery proportion (zero for empty selection),
false positives, reversed supports and empty components. Use spurious
activation, not sensitivity, for the null second component. Report failed
fits, boundary conditioning and unavailable estimates. No optional
stopping, changes to tuning rules, replacement seeds or label matching.

## Methods

Use the frozen eight-start fits, two-direction ordinary and pilot-weighted
lasso paths at all twelve existing fractions and unpenalised refits.
Pool their candidates for the baseline. Add the previous two Louis
proposals for the previous search. Withhold these decisions when the
pooled path or required pooled refits are incomplete. If only the
augmentation is unavailable, preserve the baseline. Independently
fit the standalone [profile search](PROFILE_SELECTION.md), even when
the lasso path fails. Record the observed and conditional curvature
proposals, initial refits, regression exchanges, and up to four rounds
of predictor reallocation. Rank attained log likelihoods by the Bayesian
information criterion (BIC) and extended BIC (EBIC, coefficient one).
Record the union of previous and profile candidates as a diagnostic only
when both are available. An active numerical nuisance bound may be fixed
in a search quadratic only, never used to justify regular inference.

## Timings and computation

Time both arms on the same generated arrays in the same process, on
one allocated CPU with single-threaded linear algebra. Within each
cell, run the baseline first in 250 pairs and the profile search first
in 250. Randomise the order within each block of two and the order
of datasets within each shard. Each arm independently repeats the
same eight starting values; compare the initial full likelihoods.
The baseline clock includes both paths, all refits and rankings. The
previous procedure is timed cumulatively through augmentation. The
standalone clock includes both curvature proposals, all refits and
both final rankings. Include failed starts. Exclude generation, common
standardisation, scoring against truth, union diagnostics and file I/O.

Use elapsed wall time as primary and process CPU time as a check. On
pairs with decisions from both methods report the reference time minus
profile time, the median and quartiles of their within-sample ratios
(reference divided by profile), geometric mean ratio and Monte Carlo
error on the mean log scale. Report timings by execution order and all
attempted arm times separately. These comparisons concern the complete
algorithms, not just analytical versus numerical differentiation.

The manifest freezes task IDs, seeds, order, code, design and runtime.
Use 250 shards, two samples per cell per shard. Each completed pair is
checkpointed atomically. A stopped shard resumes by verifying and
skipping intact pairs. The separate pilot uses disjoint seeds and one
sample per cell. The dependent report requires every planned checkpoint.
