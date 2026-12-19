# Analytical regression library

The local registry has **35 named specifications**. Of these, **32** have analytical component scores and Hessians with the default links. The other three (generalised hyperbolic, Jones--Faddy skew t and Azzalini skew t) use numerical derivatives. These are counts of software specifications, not distinct inventions or a claim that every combination is identifiable.

| Response | Analytical registry names | Number |
|---|---|---:|
| Real | gaussian, student_t, skew_normal, logistic, gumbel_l, gumbel_r, hypsecant, moyal | 8 |
| Positive | gamma, exponential, lognormal, inverse_gaussian, weibull, inverse_weibull, loglogistic, log_hypsecant, log_moyal | 9 |
| Strictly between zero and one | beta, logit_normal, logit_logistic, logit_gumbel_l, logit_gumbel_r, logit_hypsecant, logit_moyal | 7 |
| Binary | bernoulli | 1 |
| Non-negative integer | poisson, nb2, geometric, zip, zinb, gp1, gp2 | 7 |

Use the family registry with the default link. The existing named search spaces are unchanged; select the new models explicitly. Automatic support discovery can include the new names. Do not select by comparing densities and masses for the same observations under incompatible measures. Check family aliases and the covariate design before interpreting any component contrast.

## What the regression parameters mean

GP-1 and GP-2 are two regression specifications for the **same generalised Poisson law**, restricted here to overdispersion. Following [the statsmodels convention](https://www.statsmodels.org/dev/generated/statsmodels.discrete.discrete_model.GeneralizedPoisson.html), the mean is mu = exp(eta) and the variance is mu (1 + alpha mu^(p-1))^2, with p in {1,2} and alpha positive. The nuisance coordinate is log(alpha). At a constant mean m, GP-1 with alpha a coincides with GP-2 with alpha a/m. They are not intrinsically distinguishable in an intercept-only design.

The 16 other additions use T(Y) = eta + sigma Z, with identity link for the **transformed location** eta, log-scale nuisance and the Jacobian of T in the response likelihood. The real models have T(y)=y, the positive models T(y)=log(y), and the bounded models T(y)=logit(y). Z has the standard logistic, left or right Gumbel, hyperbolic secant or Moyal density. The bounded set also includes a normal kernel. Gaussian and lognormal are not registered a second time. Weibull and inverse Weibull correspond to left and right Gumbel kernels, respectively, and their conventional shape is 1/sigma.

For g(z)=log f_Z(z), z=(T(y)-eta)/sigma, the two scores are -g'(z)/sigma and -1-z g'(z). The Hessian entries in order (location, mixed, log scale) are g''(z)/sigma^2, (g'(z)+z g''(z))/sigma and z(g'(z)+z g''(z)). The response Jacobian is parameter independent. For the positive laws the mean is exp(eta) E[exp(sigma Z)]. The implementation restricts sigma below 1 for inverse Weibull, log-logistic and log-hyperbolic secant and below 1/2 for log-Moyal to keep this expectation finite. For bounded variables the conditional mean is calculated by quadrature, not by applying the inverse logit to the location. The likelihood derivatives do not require quadrature. Do not equate regression slopes across unlike transformations without defining a common estimand.

## Joint information and hypothesis tests

For a fixed, unrestricted and unpenalised model with constant mixing weights,
`vectorized_louis` supports all 32 specifications above and any positive
number of components, subject to memory and numerical limits. Supply a
common response group and the default links. No numerical fallback is used.
The three numerical-only specifications cannot be passed to this routine.
The existing scalar interface is unchanged.

For a fitted `MixtureGLM` with Poisson in component 0 and NB2 in component 1,
two log means and an intercept in column zero:

~~~python
import numpy as np
from mixglm.inference import joint_information_from_model, linear_wald, nonlinear_wald

# X and y are the original training data. Supply offset=offset if fitted with one.
r = joint_information_from_model(model=model, X=X, y=y)
print(r.param_names, r.issues, r.restrictions, r.newton_decrement)
age = {"beta[0][1]": 10., "beta[1][1]": -10.}
test = linear_wald(r, age)
print(test.estimate, test.se, test.statistic, test.df, test.pvalue)
print(np.exp(test.estimate), np.exp(test.intervals))

# Joint equality of the first two slopes.
c = np.zeros((2, len(r.param_names)))
for j in range(2):
    for k, sign in enumerate((1., -1.)):
        c[j, r.param_names.index(f"beta[{k}][{j+1}]")] = sign
joint = linear_wald(r, c, null=[0., 0.])

# Direct delta-method test on the ratio scale, not the log-scale test above.
v = 10*c[0]
ratio = nonlinear_wald(r, lambda t: np.exp(v @ t),
                       lambda t: np.exp(v @ t)*v, null=1.)
~~~

The first example compares log mean ratios for a ten-unit change in
predictor 1. Exponentiating its interval preserves the bounds on the ratio
scale. A Wald test applied directly to the ratio need not have the same
finite-sample behaviour. For unlike links, check the meaning of the
regression coefficients before comparing them. The Jacobian of a nonlinear
contrast must include any nuisance terms in the estimand.

The test uses the full inverse information V and the contrast Jacobian G.
For estimate g and null value b, the statistic is
`(g-b)' (G V G')^-1 (g-b)`. Its reference law is chi-squared with one degree
of freedom per independent restriction under regular fixed-model asymptotics.
Intervals are pointwise. Dependent restrictions are rejected, not assigned
degrees of freedom by a pseudoinverse. In a standardised model the wrapper
maps coefficients back to input units and composes G with the map before
forming the contrast covariance. The direct routine uses fitted units.
Both use reference-category logits for the mixing probabilities (last
category fixed) and the nuisance coordinates named by each family.

For each observation let w be the posterior probabilities, s the complete
score and H its Hessian given a component. Louis' contribution is
`-E[H + s s' | y,x] + E[s | y,x] E[s | y,x]'`. For the conditional covariance
the mixing score can be centred by omitting the deterministic negative
probabilities. The implementation accumulates the sparse component blocks
and a single matrix product of conditional mean scores per batch. With d
parameters and batch size B, the extra storage is of order B d + d squared
for these bounded-size nuisance blocks. No observation-by-d-by-d tensor is
formed. `information_only=True` omits inversion and eligibility checks and
cannot be used for testing.

**Eligibility.** The caller must establish identification, stable labelling,
an interior regular solution, and a valid independent-observation likelihood.
This is not a test of order, zero mixing weights or boundary dispersion.
Neither model search nor prior selection on the same observations is
accounted for. The API does not reconstruct the history of a refit.
Use the original inputs and the same zero or nonzero offset. The wrapper
checks the fitted log likelihood and convergence; fitting accepts
`stationarity_tol` and `joint_polish` as optional keyword arguments.
When using the direct API supply the actual `min_pi` constraint.

The numerical checks are conservative diagnostics, not theorems. They flag
small weights, active constraints, boundary nuisance coordinates, a maximum
per-observation score or simplex residual above 1e-5, indefinite information,
condition number above 1e12, and a local Newton displacement greater than
0.01 in joint standard error units. Count regression checks for a direction
preserving all positive rows and decreasing one or more zero rows without
increasing any. Bernoulli regression checks for separation. These checks do
not exhaust the ways in which likelihood maximisation can fail. The two
Wald functions refuse any flagged result, including tuples flagged by
`audit_family_tuple`. No flag means unverified, not proven identifiable.
An inverse matrix may still be available for diagnostic use.

## Fast information for two count components

For two unrestricted, unpenalised log-mean components chosen from Poisson, NB2, GP-1 and GP-2, use the same design and offset as in fitting:

```python
from mixglm.inference import count_pair_louis

result = count_pair_louis(y=y, X=X_fit, components=components, pi=fit.pi,
                          betas=fit.betas, extras=fit.extras, offset=offset)
```

The routine returns a LouisResult in the coordinates listed in result.param_names. The conditional score covariance is w1 w2 (s1-s2)(s1-s2)' for two classes, so the sum of those matrices can be computed as one weighted matrix product. The routine recomputes memberships, uses the full joint information without a ridge and does not clip variances. It rejects near-boundary inputs and withholds covariance for non-positive or ill-conditioned information. It does not certify that the supplied parameters are a stationary point, that the model is identifiable or that interval coverage is adequate. In particular, keep the full covariance when transforming coefficients to original units. The general Louis implementation remains available for other families and larger mixtures.

## Validation

Run from the repository root with PYTHONPATH=.:src. The numerical validation command takes an output JSON path:

```sh
.venv/bin/python -m unittest discover -s tests -p test_expanded_families.py -v
.venv/bin/python -m unittest discover -s tests -p test_joint_inference.py -v
.venv/bin/python experiments/revision/validate_analytical_pairs.py /tmp/mixglm_pair_checks.json
```

The checks cover density and moment calculations, first derivatives, fitting and information. The third command checks the 138 unordered pairs with replacement within the five groups above at a fixed interior setting and two difference steps. This includes structurally problematic pairs intentionally: a correct second derivative need not give an invertible information matrix or an identified model.

These are interior checks, not uniform error bounds. Very large complete scores can cause cancellation in the general matrix assembly. For example, an intercept-only Poisson pair with means 1 and 0.5, equal weights and a count of one billion can lose a unit of curvature. Use the centred count-pair routine as a cross-check for extreme counts. Avoid evaluating the scalar analytical blocks where the likelihood clips the mean or probability. At a clipping threshold the derivatives of the smooth model need not describe the implemented objective.
