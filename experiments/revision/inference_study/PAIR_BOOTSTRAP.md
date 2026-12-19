# Joint bootstrap validation for positive and count responses

These are two independent fixed-model studies, not a continuation of
the scalar tests or the variable-selection experiment. Use the designs
in [the simulation protocol](PROTOCOL.md), with fresh random streams.
Test the two named slope differences against the same fixed vector at
every alternative, rather than against the generating value at that
alternative. For the lognormal component, a constant log-scale variance
adds a constant to the log conditional mean and does not change a slope.

| First minus second | Null vector | h |
|---|---|---|
| Gamma minus lognormal | (0.5, -0.5) | 0, +/-2, +/-4 |
| Poisson minus NB2 | (0.6, -0.6) | 0, +/-4, +/-8 |

Increase both differences by h/(2 sqrt(n)). For each pair and each of
n = 200, 500 and 1,000, use 1,000 null samples and 500 at each nonzero h.
This gives 9,000 samples per pair. Fix the two families and all regressors.
Do not impose a penalty. Do not compare power between pairs as if the
standardised effect sizes were equal.

## Computation

In the original design coordinates eliminate the two restrictions using
an orthonormal basis for the free slopes. Initialise separate regressions
in the two halves of the ordered response, using log y or log(y + 0.5)
for initialisation only. Try both family assignments. The count model
also uses the upper-half Poisson regression with the NB2 slopes initially
zero and its initial mean equal to the pooled sample mean (at least 0.1).
All count starts use initial dispersion one. Use the same starts for the
unrestricted optimisation and include the best restricted solution as
an additional feasible start. Retain the largest attained likelihood before
certification. Do not substitute the truth, a more favourable fit or a
different sample. The method is a local likelihood search.

For gamma shape, lognormal scale and NB2 dispersion alpha use the library
bounds. Optimise the count dispersion as log(1 + alpha), then return to
log(alpha) for the analytical Louis checks. When the best solution is at
the lower dispersion bound, check the one-sided derivative in the former
coordinate and the free-face score and curvature. Flag such fits. A
numerically bounded LR can be computed there but a named Poisson versus
NB2 interpretation may be lost at the Poisson limit. Do not use a regular
Wald statistic at an unrestricted boundary. Withhold other uncertified
fits, including near-boundary solutions not on the checked face.

Require full or tangent positive definite information with condition
number at most 1e12, scaled squared score at most 1e-4, maximum projected
per-observation score and mixing-weight check at most 1e-6, likelihood
agreement and nesting within 1e-6, and restrictions within 1e-9. Check
count recession directions. Report failures rather than changing tolerances.

## Calibration and reporting

Given the observed design and the restricted estimate, independently draw
memberships and responses for 499 bootstrap samples. Use the fitted gamma
shape and mean, lognormal location and scale, or Poisson and gamma-mixed
Poisson means and fitted NB2 dispersion. Apply the same fitting algorithm
to every sample. With k bootstrap LR statistics at least as large as the
observed value and m missing, use [(1+k)/500, (1+k+m)/500]. Reject at
level 0.05 when the upper bound is at most 0.05. Withhold the decision
when the lower bound is at most 0.05 but the upper bound exceeds 0.05.
Never replace failed draws.

Compare bootstrap and chi-square LR tests on common available samples.
Give the three-way comparison with the joint Wald test on common interior
fits. Report both the bounded and interior results even if they differ.
Show the available and planned denominators, worst-case missing-decision
bounds, Wilson intervals, paired differences and Monte Carlo standard
errors separately for each pair, n and signed h. Record endpoint and
failure frequencies separately for outer and bootstrap samples.
Orientation relative to the generating regressions is diagnostic only.

The independent engineering pilot uses 10 null samples and five per
signed alternative for each pair and sample size, with 99 bootstrap draws
and denominator 100. It checks computation and reporting, not calibration
or power. Its results are never pooled with the production samples.
