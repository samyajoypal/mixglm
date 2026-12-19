"""Wald inference for regular, prespecified, unpenalised mixture regressions.

The caller must justify identification, consistent labelling, an interior
maximum and independent observations. A numerical screen cannot establish
these assumptions. These are not tests of mixture order or post-selection tests.
"""
from dataclasses import dataclass, replace
from collections.abc import Mapping

import numpy as np
from scipy.stats import chi2, norm

from .vectorized import JointInformation, vectorized_louis
from .louis import _build_index


@dataclass(frozen=True)
class WaldResult:
    """Joint chi-squared test and pointwise (not simultaneous) intervals."""
    estimate: np.ndarray
    null: np.ndarray
    covariance: np.ndarray
    se: np.ndarray
    intervals: np.ndarray
    level: float
    statistic: float
    df: int
    pvalue: float


def _change_coordinates(result, matrix):
    """Exact linear map from fitted to input coordinates, keeping fit diagnostics."""
    a = np.asarray(matrix, float)
    inverse = np.linalg.inv(a)
    cov = None if result.cov is None else a @ result.cov @ a.T
    return replace(result, theta_hat=a @ result.theta_hat, score=inverse.T @ result.score,
                   info=inverse.T @ result.info @ inverse, cov=cov,
                   fit_map=a, fit_cov=result.cov, fit_theta=result.theta_hat,
                   se=None if cov is None else np.sqrt(cov.diagonal()))


def joint_information_from_model(*, model, y, X, offset=None, batch_size=8192):
    """Recompute information using training data. Return input-scale slopes.

    Standardisation is undone jointly, including the intercept and all cross
    blocks. Conditioning and stationarity are screened on the fitting scale.
    """
    fit = model.result_
    if fit is None or not fit.converged:
        raise ValueError("A converged fit is required")
    if any(fit.history.get("stationarity_count_zero_recession", ())):
        raise ValueError("Count recession direction detected by optimiser")
    x = np.asarray(X, float)
    xfit = model._X_fit_scale(x)
    if fit.responsibilities.shape[0] != len(x):
        raise ValueError("Provide the original training data")
    offset = model._validate_offset(offset, len(x))
    result = vectorized_louis(y=y, X=xfit, components=model.components, pi=fit.pi,
                              betas=fit.betas, extras=fit.extras, offset=offset,
                              batch_size=batch_size, min_pi=model.min_pi_)
    if not np.isclose(result.loglik, fit.loglik, rtol=1e-10, atol=1e-8):
        raise ValueError("Log likelihood differs from fit; check training data and offset")
    if not model.standardize_:
        return result
    if not np.all(x[:, 0] == 1):
        raise ValueError("Standardisation requires an intercept in column zero")
    p = x.shape[1]
    block = np.column_stack([model.scaler_.beta_to_original_scale(e) for e in np.eye(p)])
    a = np.eye(len(result.theta_hat))
    for s in _build_index(model.components, p).beta_slices:
        a[s, s] = block
    return _change_coordinates(result, a)


def _check_fit(result):
    if not isinstance(result, JointInformation):
        raise TypeError("Use the full, unregularised JointInformation result")
    if result.issues or result.restrictions:
        raise ValueError("Wald inference withheld: " + ", ".join(result.issues + result.restrictions))
    if result.cov is None or not np.isfinite(result.condition):
        raise ValueError("Full inverse information is required")


def _wald(result, estimate, jac, null, level):
    estimate = np.atleast_1d(np.asarray(estimate, float))
    jac = np.atleast_2d(np.asarray(jac, float))
    target = np.asarray(null, float)
    q = estimate.size
    if target.ndim == 0:
        target = np.full(q, float(target))
    if (q == 0 or estimate.shape != (q,) or target.shape != (q,)
            or jac.shape != (q, len(result.theta_hat))):
        raise ValueError("Incompatible estimate, Jacobian or null dimensions")
    if not 0 < level < 1 or not all(np.isfinite(v).all() for v in (estimate, jac, target)):
        raise ValueError("Require finite contrasts and 0 < level < 1")
    if result.fit_map is None:
        cov = jac @ result.cov @ jac.T
    else:
        # Cancel centring before forming products with large raw intercepts.
        fitted_jac = jac @ result.fit_map
        cov = fitted_jac @ result.fit_cov @ fitted_jac.T
    cov = (cov + cov.T) / 2
    if not np.isfinite(cov).all() or np.any(cov.diagonal() <= 0):
        raise ValueError("Invalid contrast variance")
    se = np.sqrt(cov.diagonal())
    # Work in standardised contrast units so that changing units does not
    # change the numerical rank check or the test.
    corr = cov / se[:, None] / se[None, :]
    eig = np.linalg.eigvalsh(corr)
    if eig[0] <= 1e-12 * eig[-1]:
        raise ValueError("Dependent or ill-conditioned restrictions")
    u = np.linalg.solve(np.linalg.cholesky(corr), (estimate - target) / se)
    statistic = float(u @ u)
    width = norm.isf((1 - level) / 2) * se
    intervals = np.column_stack([estimate - width, estimate + width])
    return WaldResult(estimate, target, cov, se, intervals, level, statistic, q,
                      float(chi2.sf(statistic, q)))


def linear_wald(result, contrast, null=0., *, level=.95):
    """Test C theta = null. Supply a vector, matrix or name-to-weight mapping.

    A scalar null is broadcast over the rows. For example, with compatible
    links, {'beta[0][1]': 1, 'beta[1][1]': -1} compares the first slopes.
    """
    _check_fit(result)
    if isinstance(contrast, Mapping):
        row = np.zeros_like(result.theta_hat)
        for key, weight in contrast.items():
            row[result.param_names.index(key)] = float(weight)
        contrast = row
    c = np.atleast_2d(np.asarray(contrast, float))
    if c.ndim != 2 or c.shape[1] != len(result.theta_hat):
        raise ValueError("Expected one column per model parameter")
    value = (c @ result.theta_hat if result.fit_map is None
             else (c @ result.fit_map) @ result.fit_theta)
    return _wald(result, value, c, null, level)


def nonlinear_wald(result, function, jacobian, null=0., *, level=.95):
    """Test g(theta) = null with the supplied analytical Jacobian (one row per output).

    Both callables take theta in result.param_names order. Wald statistics
    need not be invariant to nonlinear reparametrisation in finite samples.
    """
    _check_fit(result)
    return _wald(result, function(result.theta_hat.copy()), jacobian(result.theta_hat.copy()),
                 null, level)
