# Fixed-model tests and support selection

## Confirmatory simulation design

This is a new simulation prompted by a retrospective assessment of the
previous production archive. It does not replace those results. The primary
estimand is the difference D between components in the effect of increasing
the first two predictors by one unit each. The order is Gaussian minus
Student t. With identity links D is a change in conditional mean on the
response scale. The models have two fixed families, constant weights,
four slopes in each component and separate intercepts and scales. The
degrees of freedom are estimated, not fixed at their generating value.

The four predictors are jointly standard normal with correlation
0.2 raised to the index distance. The weights are 0.6 and 0.4. The
intercepts are 1 and -0.5. At the null the slopes are
(0.575, -0.625, 1.2, -0.4) and (-0.875, 0.825, -1, 0.6).
Both error scales are one; the Student distribution has four degrees of
freedom. For each n in 200, 500, 1000, add h/(4 sqrt(n)) to each of
the first two Gaussian slopes and subtract it from each corresponding
Student slope. Thus D=h/sqrt(n) exactly. This centres the original
contrast at zero without making the two regression functions identical.
The archived null at D=-0.3 is a different experiment.

For each n, use 1,000 independent replicates at h=0 and 500 at each of
h=-8,-4,4,8. Seeds are distinct between scenarios and from the pilot.
At size 0.05, 1,000 replicates give a nominal Monte Carlo standard
error of 0.69 percentage points if all are usable. The primary test is
the two-sided one-degree-of-freedom Wald test of D=0 using the joint
observed information. Record rejection against each signed alternative
separately. Also record 95% interval coverage of the generating D, bias,
empirical standard deviation, mean estimated standard error, and the
two-dimensional Wald test of both slope differences at their true values.
The latter measures size, not power.

Compare with a one-degree-of-freedom likelihood-ratio (LR) test of the
same scalar null. This comparison uses the same eligible unrestricted
fits. Eliminate a slope exactly in standardised coordinates and optimise
the remaining regression, nuisance and mixing parameters. Start from the
best solution projected onto the null and a second distinct fitted
regression if available. Check the restricted score and curvature in the
tangent space. Withhold an LR statistic for an uncertified null solution,
a boundary or a restricted log likelihood higher by more than 1e-6.
Use paired denominators for test differences. These are local numerical
maxima; the LR calculation is not guaranteed to find the global optimum.

## Numerical protocol

Use unpenalised estimation with the first eight starts: both assignments
of quantile and response k-means clusters with component regression
initialisation, followed by four random starts. After at most five EM
sweeps switch to joint optimisation with a 1e-6 first-order tolerance.
Select the largest log likelihood among converged starts, then assess
eligibility. Do not select a lower-ranked fit for a more favourable
interval. Keep family labels fixed. Report the frequency of a fitted
regression closer in Euclidean coefficient distance to the reversed
generating pair as a diagnostic only, never as an exclusion criterion.
On replicates 0, 20, 40, ... of each cell extend the same eight starts
to 50 with additional random starts. Report likelihood improvements
above 1e-4, changes in eligibility and decisions; never substitute these
fits into the primary series. The nominal budgets refer to starts
attempted, not to the number of distinct modes.

The [implementation guide](../../../docs/analytical_family_library.md)
gives the information and boundary checks. Report all available/planned
counts, conditional size and power, confidence set coverage over all
planned replicates treating missing sets as noncoverage, and Monte
Carlo uncertainty. Report breakdowns by reason for missing results.
At a true null, report the range obtained by assigning all missing
decisions first to nonrejection then to rejection. Do not interpret an
absent result as a valid nonrejection. No empirical critical value is
estimated from these test replicates.

## Extension to other response types

The extension uses the same n, replication counts, general fitting
procedure and exclusion rules. Use Gamma minus lognormal with
h in 0, +/-2, +/-4, and Poisson minus NB2 with h in 0, +/-4, +/-8.
These are different experiments, not power comparisons at equal
standardised effect sizes. Both measure the difference of changes in
log conditional means. The lognormal log-scale variance is constant.
Test on the log scale and exponentiate the interval when reporting
the ratio of mean ratios. Do not equate this with a direct delta-method
test of the ratio, which had less reliable calibration in the archive.

The underlying generators in `prepare_revision_inputs.synthetic` use the
same four-predictor design. The Gamma weight, shape and intercept are
0.55, 30 and -0.6; the lognormal intercept and log-scale standard deviation
are 1 and 1. Null slopes are (0.175, -0.175, 0.15, -0.10) and
(-0.325, 0.325, -0.25, 0.20). The Poisson weight and intercept are 0.6
and 2.5. NB2 has intercept 0 and quadratic dispersion 2. The null slopes
are (0.3, -0.3, 0.3, -0.3) and their negatives. Apply the same signed
local displacement to all three designs. The new data streams do not
reuse production or pilot replicates.

## Secondary variable-selection experiment

This study is separate from the hypothesis tests. Fix each family pair
and estimate two intercepts and 19 slopes per component at n=500 and
1,000, with 300 paired datasets per cell. Use the original sparse
generator, not the null-centred alternative design. Predictors 1 to 4
enter only component 1 and predictors 5 to 8 only component 2. The nonzero
slopes are the original dense slope vectors of the corresponding family
in `prepare_revision_inputs.synthetic`. All 30 other slope coordinates are
zero. Predictors have the same autoregressive correlation as above.

Compare ordinary lasso with a fixed score-weighted lasso on the same
standardised predictors. Only slopes are penalised. On the summed
log-likelihood scale the penalty is lambda times the sum of
w[k,j] |beta[k,j]|. Ordinary lasso has unit weights. In the weighted
version take the square root of the average of tau[i,k] times the
squared component slope score, with a floor of 1e-8. Obtain scores
and posterior probabilities from one full unpenalised pilot fit on
the same training data, then freeze the weights. This estimates a
complete-data score scale, not equal selection probabilities or a
post-selection covariance.

Use the best converged intercept-only fit as a local reference. Write
g[k,j] for its summed observed slope score. For each scheme set
lambda_ref=max |g[k,j]|/w[k,j]. This is the zero-slope first-order
threshold at that fit, not a global maximum penalty for a mixture.
Use fractions 1/256, 1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2,
3/4, 1, 1.5 and 2. This replaces the fixed absolute grid; the
previous maximum of 20 is not used. Include the full and intercept-only
models explicitly, even when the penalised path does not reach them.
Report how often the last fitted support is nonempty or the selected
nontrivial support occurs only at the largest penalty. Do not adjust
the grid after inspecting recovery rates.

Trace the path in both directions from the full and intercept-only
fits. At each fraction take the larger certified penalised objective.
Use a 1e-5 slope threshold. Refit each distinct mask without a penalty,
sharing an identical mask's likelihood across the two methods, but not
adding masks to a method that did not propose them. Compare the best
feasible warm initialisation with two cold assignments or the original
full/empty fit. Require a certified refit no worse than its feasible
baseline within 1e-6. Rank by -2 log likelihood + df log n, counting
all free intercepts, selected slopes, nuisance parameters and one mixing
parameter. This is a ranking criterion, not a general consistency claim.

Report complete paths, failures, boundary warnings, empty components,
exact recovery, component-specific support size, sensitivity and mean
false discovery proportion. A method is complete only if every
fraction has a converged candidate and every distinct proposed mask
has an eligible refit. Use both complete-case and planned denominators
for exact recovery, and paired comparisons on jointly complete cases.
Exclude intercepts from every support metric. Do not report the
fixed-model Wald or LR tests on the selected models.
