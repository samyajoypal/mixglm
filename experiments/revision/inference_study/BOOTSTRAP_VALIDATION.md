# Independent validation of the joint Gaussian and Student t tests

The [fixed design](PROTOCOL.md) specifies the distributions, regressors,
weights and slope displacement. The data and bootstrap random streams
are independent of the scalar study and the preliminary samples.

At each of n = 200, 500 and 1,000 generate 1,000 samples at h = 0 and
500 at each of h = -8, -4, 4 and 8. The joint null fixes the first two
Gaussian minus Student t slope differences at (1.45, -1.45). Both
generating differences shift by h/(2 sqrt(n)); the tested vector remains
fixed. The two families and covariates are prespecified. Neither variable
selection nor a penalty enters estimation.

## Fitting rules

Compute the restricted and unrestricted maxima on each original sample
and on every bootstrap draw by the same deterministic search. Split pooled
regression residuals according to their product with the specified slope
contrast in the design. Project the resulting two regressions and their
reverse onto the null, with equal initial weights, unit scales and eight
degrees of freedom. Optimise both, retain the higher restricted likelihood,
and include this solution as a feasible unrestricted start. Also try its
reverse with eight degrees of freedom and the original residual split.
No fit uses the true orientation, the parent estimates as starting values
or the latent labels.

Use the original numerical bounds, optimising q=2/nu instead of log(nu-2).
Check nested likelihoods to 1e-6 and cross-check each optimum against
analytical Louis likelihood and curvature. Require a projected per-case
score at most 1e-6, the mixing-weight check, positive tangent information
with condition number at most 1e12, and a squared information-scaled
score at most 1e-4. Reject collapsed scales and small or active weights.
The LR itself does not invert a full covariance. Retain a constrained
degrees-of-freedom endpoint for the bounded LR only if it passes the
one-sided gradient check and free-face checks. Flag these fits explicitly.
Do not treat them as regular interior fits or compute a Wald test at
an unrestricted boundary. A stationary point is not proof of global
optimality.

## Decisions

For each available pair of original fits, simulate 499 independent
response vectors from the fitted joint null, conditional on X. Refit
both models on every vector. No failed draw
is replaced. With k valid bootstrap statistics at least as large as the
observed likelihood-ratio statistic and m missing, use the rank bounds
[(1+k)/500, (1+k+m)/500]. Reject at 5% if the upper bound is at most
0.05, retain if the lower bound exceeds 0.05 and otherwise record an
unresolved decision. This gives at most 4,491,000 bootstrap pairs for
9,000 independent outer samples.

The primary comparison is the bootstrap against the chi-square reference
for the same bounded likelihood-ratio statistic on common samples, for
each n and h separately. Report rejection rates, 95% Wilson intervals,
paired differences with Monte Carlo standard errors, availability and
worst-case bounds over all planned samples. Report the joint Wald test
where defined, and compare all three procedures on common interior fits.
Tabulate degrees-of-freedom endpoints and numerical failures separately.
Assess regression reversals using the generating coefficients only for
diagnosis, never for fitting or exclusion. Do not select the sample size,
alternative, estimator or denominator after inspecting the validation.

With complete data the Monte Carlo standard error is about 0.69 percentage
points for a null rate of 5% and at most 2.24 points for each power
estimate. The design measures the performance of this finite-draw
procedure. It does not validate inference after selection or for other
family pairs.
