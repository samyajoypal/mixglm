# Independent Gaussian and Student t bootstrap pilot

The [fixed-model design](PROTOCOL.md) specifies the distributions, input
scale, regressors, constant weights and slope displacement. This separate
pilot concerns the labelled two-dimensional null d=(1.45,-1.45), not the
scalar null and not an unordered pair. At each of n=200 and 500 take 300
fresh samples at h=0 and 100 each at h=-8 and 8. In the latter cells both
differences move by h/(2 sqrt(n)). Do not change the null for the power
calculations. Use distinct deterministic data and bootstrap seeds, separate
from the fixed study and its preliminary experiments. No penalty or
variable selection is used.

## Computation

Compute the restricted and unrestricted maxima on each original sample
and on every bootstrap draw by the same deterministic search. Split pooled
regression residuals according to their product with the specified slope
contrast in the design. Project the resulting two regressions and their
reverse onto the null, with equal initial weights, unit scales and eight
degrees of freedom. Optimise both, retain the higher restricted likelihood,
and include this solution as a feasible unrestricted start. Also try its
reverse with eight degrees of freedom and the original residual split.
No fit uses the true orientation, the parent estimates as starting values
or the latent labels. This differs from the original eight-start search.
Use paired comparisons within this pilot, not changes from archived rates,
to assess calibration.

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

For each available pair use T=2(log L_full - log L_null). Hold X fixed.
Simulate 99 independent draws of the complete response vector from
the estimated null, regenerating class membership and errors with the
estimated weights, regression functions, response scales and degrees
of freedom. Re-estimate all parameters in both models on every draw.
The Monte Carlo p-value is (1 + number of T* >= T)/100. Reject at
p <= 0.05. This is a plug-in bootstrap, not an exact test of a composite
null. It has coarse resolution and is intended for a pilot.

Never replace failed draws. If m results are missing, bound the p-value
by counting none and then all m as exceedances. Reject only if the upper
bound is at most 0.05, retain only if the lower bound is above 0.05,
and otherwise mark the comparison unresolved. Missing original fits
are also unavailable. Keep endpoint counts separate from failures.

The main comparison is the bootstrap and nominal chi-square LR on
the same available outer samples. Report both the bounded procedure
and the prespecified subset with interior outer fits. Keep the same
bounded bootstrap distribution for both. Also show Wald results where
available, numbers of reversals, failure bounds over planned samples,
95% Wilson intervals and paired Monte Carlo standard errors. At 5%
size with 300 available samples the Monte Carlo standard error is
1.26 percentage points. At 50% power with 100 it is 5 points. This
experiment can screen for gross distortion but cannot establish
equivalence to nominal size, nor general validity across family pairs.
