# Application protocol, 19 December 2026

This is a local analysis freeze after exploratory screening, not a prospective
registration. Do not change the applications, endpoints or support rules in
response to the validation scores. The earlier studies used all RAND baseline
records. No independent RAND baseline sample remains.

## Prediction

* RAND: first observed year per participant, annual non-physician visits
  (notmdvis). Retain wide.RAND, including its site indicators. Compare
  Poisson, negative binomial with quadratic variance (NB2) and all three
  unordered pairs. The target is Poisson + NB2 and the primary comparator
  is NB2 + NB2. Refit on all 5,912 participants for BIC and use a new
  five-fold partition (one out-of-fold prediction per person).
  Assign whole site, plan and family-income cells to folds with the fixed
  seed below. These cells approximate shared household characteristics;
  they are not documented household identifiers. This is internal validation.
* NHANES: adults aged at least 20 with recorded glycohaemoglobin (HbA1c).
  Use the 20 predictors, transformations and locked partition in continuous_data.
  The target is log-logistic + inverse Weibull, the comparator two log-logistic
  regressions. Use the existing 3,997-person development fits, not refits on
  validation outcomes. Report all four single regressions and ten pairs from
  continuous.EXPANDED on the 1,021 previously reserved people in six masked
  sampling units. Impute with development medians. These are sample-level
  predictions, not population estimates. The split holds out sampling units
  within the same survey, not an external survey.
* Use 32 starts for pairs, one for single regressions, retaining the best
  converged dense solution. Use the same Louis profile procedure and extended
  BIC (EBIC) support selection as in the pilot. Compare unpenalised refits
  by ordinary BIC and mean out-of-sample log probability mass or density.
  The primary predictive comparison is selected target minus selected
  comparator on identical rows. Also report unrestricted fits, mixture-mean
  RMSE and, for HbA1c, probabilities over the recorded value plus or minus
  0.05 percentage points. No replacement of failed models, re-ranking to
  change the target, or test-set tuning. Report paired differences by fold
  or sampling unit, not an independent-rows test of predictive superiority.

## Inference

The inferential models are unpenalised with both components using all
predictors. They are separate from the sparse prediction models. For RAND
use the original baseline sample, and label all inference exploratory.
For NHANES refit only in the reserved subset after scoring, with the frozen
development imputation and scaling, 32 starts and no model selection.
Do not pool this subset with development data. Use the same reserved
outcomes for two specified analyses, not two independent replications.

The primary null in each application is equality of the two slopes for
age per decade and female versus male jointly. Report the two contrasts,
first family minus second, with pointwise 95% model-based intervals, and
a joint two-degree-of-freedom Wald statistic using the full analytical
Louis information. Exponentiated differences are ratios of component
mean ratios. Report individual component estimates and standard errors.
These are conditional associations; NHANES age is top-coded at 80.
Withhold tests on convergence, boundary, stationarity, rank, recession
or information failures. Do not substitute a different test in that event.
Report empirical score-sandwich standard errors by observation and by
the specified cells or masked sampling units as sensitivity checks; six
units do not warrant a cluster-asymptotic significance claim. Model-based
reference probabilities assume independent, correctly specified observations,
regularity and a consistent interior solution. They are not design-based,
post-selection or multiplicity-adjusted tests. No test of component number,
family choice, or the absence of omitted slopes is intended.

The RAND partition seed uses seed_for("applications-frozen-1", "rand-folds").
All task seeds and file digests are recorded in the freeze manifest. The
protocol applies only to the two fixed target pairs, not all family tuples
supported by the software.
