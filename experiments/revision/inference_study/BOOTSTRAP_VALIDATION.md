# Independent validation of the joint Gaussian and Student t tests

The [fixed design](PROTOCOL.md) and [bootstrap fitting rules](BOOTSTRAP.md)
define the generator and estimator. This validation changes only the
sample sizes, replication counts, random streams and number of bootstrap
draws relative to the bootstrap pilot. The pilot is not pooled with the
validation. No pilot estimates initialise the fits.

At each of n = 200, 500 and 1,000 generate 1,000 samples at h = 0 and
500 at each of h = -8, -4, 4 and 8. The joint null fixes the first two
Gaussian minus Student t slope differences at (1.45, -1.45). Both
generating differences shift by h/(2 sqrt(n)); the tested vector remains
fixed. The two families and covariates are prespecified. Neither variable
selection nor a penalty enters estimation.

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
