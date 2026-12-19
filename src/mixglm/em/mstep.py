# src/mixglm/em/mstep.py
from __future__ import annotations

from typing import Dict, Any, Tuple
import numpy as np
from scipy import special
from scipy.optimize import minimize

from mixglm.model.mixture_glm import ComponentSpec
from mixglm.optim.proximal import prox_grad
from mixglm.optim.scipy_opt import scipy_minimize_box
from mixglm.optim.finite_diff import finite_diff_grad
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.bernoulli import BernoulliFamily
from mixglm.families.beta import BetaFamily
from mixglm.families.exponential import ExponentialFamily
from mixglm.families.geometric import GeometricFamily
from mixglm.families.poisson import PoissonFamily
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.generalized_poisson import GeneralizedPoissonFamily
from mixglm.families.transformed_location import TransformedLocationFamily
from mixglm.families.student_t import StudentTFamily
from mixglm.families.gamma import GammaFamily
from mixglm.families.lognormal import LogNormalFamily
from mixglm.families.inverse_gaussian import InverseGaussianFamily
from mixglm.families.skew_normal import SkewNormalFamily
from mixglm.families.zip import ZIPoissonFamily
from mixglm.families.zinb import ZINB2Family
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.links.logit import LogitLink
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.elastic_net import ElasticNetPenalty
from mixglm.penalties.ridge import RidgePenalty
from mixglm.penalties.weighted_lasso import WeightedLassoPenalty

Array = np.ndarray


def _analytic_domain(*, y, eta, comp, extra):
    """Audit exact implementations, including floors in existing score blocks."""
    identity_families = (GaussianFamily, StudentTFamily, SkewNormalFamily, LogNormalFamily,
                         TransformedLocationFamily)
    log_families = (PoissonFamily, NegativeBinomial2Family, ZIPoissonFamily, GeometricFamily,
                    ExponentialFamily,
                    ZINB2Family, GammaFamily, InverseGaussianFamily, GeneralizedPoissonFamily)
    family_type = type(comp.family)
    if not ((family_type in identity_families and type(comp.link) is IdentityLink)
            or (family_type in (BernoulliFamily, BetaFamily) and type(comp.link) is LogitLink)
            or (family_type in log_families and type(comp.link) is LogLink)):
        raise NotImplementedError("unsupported_derivative")
    if not np.all(np.isfinite(eta)):
        raise NotImplementedError("nonfinite_derivative")
    comp.family.support.validate_y(y)
    comp.family.validate_extra(extra)
    if not all(np.all(np.isfinite(value)) for value in extra.values()):
        raise NotImplementedError("nonfinite_derivative")
    if type(comp.link) is LogLink and np.any(np.abs(eta) >= 700.0):
        raise NotImplementedError("clipped_domain")
    mu = comp.link.inverse(eta)
    if family_type in (BernoulliFamily, BetaFamily, ExponentialFamily, GeometricFamily):
        from mixglm.inference.vectorized import _domain
        try:
            _domain(comp.family.name, y, mu)
        except ValueError as exc:
            raise NotImplementedError("clipped_domain") from exc
    if family_type in log_families and np.any(mu <= 0.0):
        raise NotImplementedError("clipped_domain")
    if family_type in (GammaFamily, InverseGaussianFamily) and np.any(mu <= 1e-12):
        raise NotImplementedError("clipped_domain")
    if family_type in (GammaFamily, InverseGaussianFamily, LogNormalFamily) and np.any(y <= 1e-300):
        raise NotImplementedError("clipped_domain")
    floors = {
        GaussianFamily: (("log_sigma2", 1.0),),
        StudentTFamily: (("log_sigma", 2.0), ("log_nu_m2", 1.0)),
        SkewNormalFamily: (("log_scale", 1.0),),
        LogNormalFamily: (("log_sigma", 1.0),),
        GammaFamily: (("log_shape", 1.0),),
        InverseGaussianFamily: (("log_lambda", 1.0),),
    }
    for name, multiplier in floors.get(family_type, ()):
        value = np.exp(multiplier * float(extra[name]))
        if not np.isfinite(value):
            raise NotImplementedError("nonfinite_derivative")
        if value <= 1e-12:
            raise NotImplementedError("clipped_domain")
    if family_type in (NegativeBinomial2Family, ZINB2Family, GeneralizedPoissonFamily):
        alpha = np.exp(float(extra["log_alpha"]))
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise NotImplementedError("nonfinite_derivative")
    if family_type is GammaFamily and np.any(mu / np.exp(extra["log_shape"]) <= 1e-300):
        raise NotImplementedError("clipped_domain")
    return mu


def _analytic_scores(*, y, eta, comp, extra, nuisance=True):
    """Per-observation scores, never finite differences or name-based dispatch."""
    y = np.asarray(y, dtype=float)
    mu = _analytic_domain(y=y, eta=eta, comp=comp, extra=extra)
    family_type = type(comp.family)
    extra_score = np.zeros((len(y), len(comp.family.extra_param_names)))
    if family_type is GaussianFamily:
        variance = np.exp(float(extra["log_sigma2"]))
        residual = y - mu
        score = residual / variance
        extra_score[:, 0] = 0.5 * (residual * residual / variance - 1.0)
    elif family_type is ExponentialFamily:
        score = y / mu - 1.
    elif family_type is GeometricFamily:
        score = (y - mu) / (1. + mu)
    elif family_type is BernoulliFamily:
        score = y - mu
    elif family_type is BetaFamily:
        phi = np.exp(float(extra["log_phi"]))
        a, b = mu * phi, (1. - mu) * phi
        u, v = np.log(y) - special.digamma(a), np.log1p(-y) - special.digamma(b)
        score = phi * mu * (1. - mu) * (u - v)
        extra_score[:, 0] = phi * special.digamma(phi) + a * u + b * v
    elif family_type is TransformedLocationFamily:
        score, _, extra_score[:, 0], _, _ = comp.family.derivatives(y, mu, extra)
    elif family_type is GeneralizedPoissonFamily:
        score, _, extra_score[:, 0], _, _ = comp.family.loglink_derivatives(y, mu, extra)
    elif family_type in (PoissonFamily, NegativeBinomial2Family, ZIPoissonFamily, ZINB2Family):
        from scipy.special import expit
        from mixglm.families._count_numerics import nb2_loglink_derivatives, nb2_logpmf

        is_nb = family_type in (NegativeBinomial2Family, ZINB2Family)
        if is_nb:
            alpha = np.exp(float(extra["log_alpha"]))
            score, _, extra_score[:, 0], _, _ = nb2_loglink_derivatives(y, mu, alpha)
        else:
            score = y - mu
        if family_type in (ZIPoissonFamily, ZINB2Family):
            lt = float(extra["logit_theta"])
            theta = expit(lt)
            zero = y == 0
            lp0 = nb2_logpmf(y[zero], mu[zero], alpha) if is_nb else -mu[zero]
            base_weight = expit(lp0 - lt)
            score[zero] *= base_weight
            if is_nb:
                extra_score[zero, 0] *= base_weight
            extra_score[:, -1] = -theta
            extra_score[zero, -1] = expit(lt - lp0) - theta
    elif family_type is StudentTFamily:
        # First-order algebra from inference.analytic_blocks, without Hessians.
        sigma2 = np.exp(2.0 * float(extra["log_sigma"]))
        w = np.exp(float(extra["log_nu_m2"]))
        nu = 2.0 + w
        residual = y - mu
        residual2 = residual * residual
        denominator = nu * sigma2 + residual2
        score = (nu + 1.0) * residual / denominator
        extra_score[:, 0] = -1.0 + (nu + 1.0) * residual2 / denominator
        u = residual2 / sigma2
        q = 1.0 + u / nu
        c1 = 0.5 * special.digamma((nu + 1.0) / 2.0)
        c1 -= 0.5 * special.digamma(nu / 2.0)
        c1 -= 0.5 / nu
        extra_score[:, 1] = w * (
            c1 - 0.5 * np.log(q) + 0.5 * (nu + 1.0) * u / (nu * (nu + u))
        )
    elif family_type is LogNormalFamily:
        sigma = np.exp(float(extra["log_sigma"]))
        sigma2 = sigma * sigma
        residual = np.log(y) - mu
        score = residual / sigma2
        extra_score[:, 0] = -1.0 + residual * residual / sigma2
    elif family_type is GammaFamily:
        shape = np.exp(float(extra["log_shape"]))
        score = shape * (y - mu) / (mu * mu) * mu
        extra_score[:, 0] = shape * (
            np.log(y) - y / mu - special.digamma(shape) - np.log(mu) + np.log(shape) + 1.0
        )
    elif family_type is InverseGaussianFamily:
        precision = np.exp(float(extra["log_lambda"]))
        score = precision * (y - mu) / (mu ** 3) * mu
        A = (y - mu) ** 2 / (2.0 * mu * mu * y)
        extra_score[:, 0] = 0.5 - precision * A
    elif family_type is SkewNormalFamily:
        from mixglm.inference.analytic_blocks import _skew_normal_mills

        scale = np.exp(float(extra["log_scale"]))
        shape = float(extra["shape"])
        z = (y - mu) / scale
        t = shape * z
        mills = _skew_normal_mills(t)
        lz = -z + shape * mills
        score = -lz / scale
        extra_score[:, 0] = -1.0 - z * lz
        extra_score[:, 1] = z * mills
    else:
        raise NotImplementedError("unsupported_derivative")
    if not np.all(np.isfinite(score)) or (nuisance and not np.all(np.isfinite(extra_score))):
        raise NotImplementedError("nonfinite_derivative")
    return score, extra_score


def _analytic_coefficient_gradient(*, X, y, weights, comp, beta, extra, offset):
    """Weighted NLL gradient for audited family/link pairs in smooth domains."""
    score, _ = _analytic_scores(y=y, eta=X @ beta + offset, comp=comp, extra=extra,
                                nuisance=False)
    return -(X.T @ (weights * score))


def _analytic_extra_gradient(*, X, y, weights, comp, beta, extra, offset):
    """Weighted NLL gradient in the family's transformed nuisance coordinates."""
    _, score = _analytic_scores(y=y, eta=X @ beta + offset, comp=comp, extra=extra)
    return -(np.asarray(weights) @ score)


def _coefficient_kkt(beta, gradient, comp):
    """Infinity norm of the minimum penalty-subgradient residual, raw sum scale.

    Fixed coordinates are excluded; the first coordinate is never penalized.
    Direct scores avoid declaring rounded-away proximal steps stationary.
    """
    beta = np.asarray(beta, dtype=float)
    mask = np.ones(beta.size, dtype=bool) if comp.coef_mask is None else np.asarray(comp.coef_mask, dtype=bool)
    residual = np.asarray(gradient, dtype=float).copy()
    penalty = comp.penalty
    if np.any(mask[1:]):
        if type(penalty) is NoPenalty:
            l1, l2 = 0.0, 0.0
        elif type(penalty) is LassoPenalty:
            l1, l2 = penalty.lam, 0.0
        elif type(penalty) is WeightedLassoPenalty:
            l1, l2 = penalty.lam * np.asarray(penalty.weights), 0.0
        elif type(penalty) is RidgePenalty:
            l1, l2 = 0.0, penalty.lam
        elif type(penalty) is ElasticNetPenalty:
            l1 = penalty.lam * penalty.l1_ratio
            l2 = penalty.lam * (1.0 - penalty.l1_ratio)
        else:
            raise NotImplementedError("unsupported_penalty")
        slope_gradient = residual[1:] + l2 * beta[1:]
        residual[1:] = np.where(
            beta[1:] != 0.0,
            slope_gradient + l1 * np.sign(beta[1:]),
            np.sign(slope_gradient) * np.maximum(np.abs(slope_gradient) - l1, 0.0),
        )
    return float(np.max(np.abs(residual[mask]), initial=0.0))


# def optimize_beta(
    # *,
    # X: Array,
    # y: Array,
    # tau_k: Array,
    # comp: ComponentSpec,
    # beta0: Array,
    # extra_k: Dict[str, Any],
    # max_iter: int = 200,
    # tol: float = 1e-6,
    # step0: float = 1e-2,
    # fd_eps: float = 1e-6,
# ) -> Array:
    # """
    # Optimize beta_k via proximal gradient:
      # minimize f(beta) + P(beta)
    # where f(beta) is the weighted component negative log-likelihood.
    # """
    # penalty = comp.penalty
    # family = comp.family
    # link = comp.link

    # def smooth_obj(b: Array) -> float:
        # mu = link.inverse(X @ b)
        # return family.component_nll(y=y, mu=mu, extra=extra_k, weights=tau_k)

    # res = prox_grad(
        # x0=np.asarray(beta0, dtype=float),
        # smooth_obj=smooth_obj,
        # penalty_value=penalty.value,
        # prox=penalty.prox,
        # grad=None,  # finite-diff inside prox_grad for now
        # max_iter=max_iter,
        # tol=tol,
        # step0=step0,
        # fd_eps=fd_eps,
    # )
    # return res.x

def optimize_beta(
    *,
    X: Array,
    y: Array,
    tau_k: Array,
    comp: ComponentSpec,
    beta0: Array,
    extra_k: Dict[str, Any],
    offset: Array | None = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    step0: float = 1e-2,
    fd_eps: float = 1e-6,
    diagnostics: Dict[str, Any] | None = None,
) -> Array:
    """
    Optimize beta_k using analytic bounded optimization or proximal gradient:
      minimize f(beta) + P(beta)

    IMPORTANT: We do NOT penalize the intercept (beta[0]).
    Audited L1 problems use nonnegative u-v variables for penalized slopes;
    unpenalized coordinates stay unsplit. Scaling changes coordinates only.
    Every solve needs an original-coordinate KKT check; failures retain prox.
    """
    if max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("max_iter and tol must be positive and finite.")
    if not np.isfinite(step0) or step0 <= 0:
        raise ValueError("step0 must be finite and positive.")
    penalty = comp.penalty
    family = comp.family
    link = comp.link
    offset_use = np.zeros(np.asarray(y).shape[0], dtype=float) if offset is None else np.asarray(offset, dtype=float)
    coef_mask = None
    if comp.coef_mask is not None:
        coef_mask = np.asarray(comp.coef_mask, dtype=bool)
        if coef_mask.shape != np.asarray(beta0).shape:
            raise ValueError(
                f"coef_mask must have shape {np.asarray(beta0).shape}; got {coef_mask.shape}."
            )

    def smooth_obj(b: Array) -> float:
        mu = link.inverse(X @ b + offset_use)
        return family.component_nll(y=y, mu=mu, extra=extra_k, weights=tau_k)

    def gradient(b: Array) -> Array:
        try:
            return _analytic_coefficient_gradient(
                X=X, y=y, weights=tau_k, comp=comp, beta=b,
                extra=extra_k, offset=offset_use,
            )
        except NotImplementedError:
            return finite_diff_grad(smooth_obj, b, eps=fd_eps)

    def stationarity(b: Array, g: Array) -> float:
        return _coefficient_kkt(b, g, comp) / len(y)

    # ---- penalty wrapper: exclude intercept ----
    def penalty_value_no_intercept(b: Array) -> float:
        b = np.asarray(b, dtype=float)
        if b.size <= 1:
            return 0.0
        return float(penalty.value(b[1:]))

    def prox_no_intercept(b: Array, step: float) -> Array:
        b = np.asarray(b, dtype=float).copy()
        if b.size > 1:
            b[1:] = penalty.prox(b[1:], step)
        if coef_mask is not None:
            b[~coef_mask] = 0.0
        return b

    beta_start = np.asarray(beta0, dtype=float).copy()
    if coef_mask is not None:
        beta_start[~coef_mask] = 0.0
    free = np.ones(beta_start.size, dtype=bool) if coef_mask is None else coef_mask
    remaining = int(max_iter)
    bounded_failed = False
    bounded_solver = "lbfgsb"
    audited_penalty = type(penalty) in (
        NoPenalty, RidgePenalty, LassoPenalty, WeightedLassoPenalty, ElasticNetPenalty
    )
    if audited_penalty:
        try:
            g = _analytic_coefficient_gradient(X=X, y=y, weights=tau_k, comp=comp,
                                               beta=beta_start, extra=extra_k, offset=offset_use)
            old_value = smooth_obj(beta_start) + penalty_value_no_intercept(beta_start)
            if not np.isfinite(old_value) or not np.all(np.isfinite(g)):
                raise FloatingPointError("nonfinite initial objective or gradient")
            if stationarity(beta_start, g) <= tol:
                if diagnostics is not None:
                    diagnostics.update(status="converged", rejected=False, converged=True,
                                       gradient_source="analytic", solver="initial_kkt")
                return beta_start
            if np.any(free):
                l1 = np.zeros_like(beta_start)
                l2 = np.zeros_like(beta_start)
                if type(penalty) is LassoPenalty:
                    l1[1:] = penalty.lam
                elif type(penalty) is WeightedLassoPenalty:
                    l1[1:] = penalty.lam * np.asarray(penalty.weights)
                elif type(penalty) is ElasticNetPenalty:
                    l1[1:] = penalty.lam * penalty.l1_ratio
                    l2[1:] = penalty.lam * (1.0 - penalty.l1_ratio)
                elif type(penalty) is RidgePenalty:
                    l2[1:] = penalty.lam
                # z_j = scale_j * beta_j changes coordinates, not the penalty.
                largest = np.max(np.abs(X[:, free]), axis=0)
                largest = np.where(largest > 0.0, largest, 1.0)
                scale = largest * np.sqrt(np.mean((X[:, free] / largest) ** 2, axis=0))
                scale = np.where(scale > 0.0, scale, 1.0)
                if not np.all(np.isfinite(scale)):
                    raise FloatingPointError("nonfinite coordinate scale")
                split = l1[free] > 0.0
                n_plain = int(np.count_nonzero(~split))
                n_split = int(np.count_nonzero(split))
                bounded_solver = "lbfgsb_split" if n_split else "lbfgsb"
                split_l1 = l1[free][split] / scale[split]
                bounds = [(None, None)] * n_plain + [(0.0, None)] * (2 * n_split)

                def pack(b):
                    scaled = b[free] * scale
                    return np.concatenate((scaled[~split], np.maximum(scaled[split], 0.0),
                                           np.maximum(-scaled[split], 0.0)))

                def unpack(z):
                    scaled = np.empty_like(scale)
                    scaled[~split] = z[:n_plain]
                    scaled[split] = z[n_plain:n_plain + n_split] - z[n_plain + n_split:]
                    b = np.zeros_like(beta_start)
                    b[free] = scaled / scale
                    return b

                def value_gradient(z):
                    try:
                        b = unpack(z)
                        g = _analytic_coefficient_gradient(
                            X=X, y=y, weights=tau_k, comp=comp, beta=b,
                            extra=extra_k, offset=offset_use)
                        # At complementary u,v this is exactly P(beta). For
                        # overlapping u,v the linear cost removes cancellation.
                        value = smooth_obj(b) + 0.5 * np.dot(l2 * b, b)
                        value += np.dot(split_l1, z[n_plain:n_plain + n_split]
                                        + z[n_plain + n_split:])
                        g = (g + l2 * b)[free] / scale
                        jac = np.concatenate((g[~split], g[split] + split_l1,
                                              -g[split] + split_l1))
                        if not np.isfinite(value) or not np.all(np.isfinite(jac)):
                            raise FloatingPointError("nonfinite trial")
                        return value / len(y), jac / len(y)
                    except (NotImplementedError, ValueError, FloatingPointError, OverflowError):
                        return float("inf"), np.zeros_like(z)

                def count_iteration(_):
                    nonlocal remaining
                    remaining = max(0, remaining - 1)

                # A fresh inverse-Hessian estimate can recover from an early
                # relative-objective stop after a long nearly-linear trajectory.
                for _ in range(3):
                    budget_before = remaining
                    candidate = None
                    try:
                        candidate = minimize(value_gradient, pack(beta_start), jac=True,
                                             callback=count_iteration, bounds=bounds,
                                             method="L-BFGS-B", options={"maxiter": remaining,
                                                 "ftol": 0.0, "gtol": tol * 0.1 / np.max(scale),
                                                 "maxls": 50})
                    finally:
                        # Also debit failed/rejected solves. The callback keeps
                        # spent iterations charged if SciPy raises mid-solve.
                        if candidate is not None:
                            remaining = min(remaining, max(0, budget_before - max(1, int(candidate.nit))))
                    if (not np.all(np.isfinite(candidate.x))
                            or np.any(candidate.x[n_plain:] < 0.0)
                            or not np.isfinite(candidate.fun)
                            or not np.all(np.isfinite(candidate.jac))):
                        bounded_failed = True
                        break
                    b = unpack(candidate.x)
                    new_value = smooth_obj(b) + penalty_value_no_intercept(b)
                    g = _analytic_coefficient_gradient(X=X, y=y, weights=tau_k, comp=comp,
                                                       beta=b, extra=extra_k, offset=offset_use)
                    if (not np.isfinite(new_value) or new_value > old_value
                            or not np.all(np.isfinite(g))):
                        bounded_failed = True
                        break
                    stationary = stationarity(b, g) <= tol
                    if stationary and candidate.status in (0, 1):
                        if diagnostics is not None:
                            diagnostics.update(status="converged", rejected=False,
                                               converged=True, gradient_source="analytic",
                                               solver=bounded_solver)
                        return b
                    beta_start = b
                    old_value = new_value
                    bounded_failed = candidate.status not in (0, 1)
                    if remaining <= 0 or candidate.status not in (0, 1):
                        break
        except (NotImplementedError, ValueError, FloatingPointError, OverflowError):
            bounded_failed = True
    if remaining <= 0:
        if diagnostics is not None:
            diagnostics.update(status="solver_failed" if bounded_failed else "max_iter",
                               rejected=bounded_failed, converged=False, solver=bounded_solver)
        return beta_start
    res = prox_grad(
        x0=beta_start,
        smooth_obj=smooth_obj,
        penalty_value=penalty_value_no_intercept,
        prox=prox_no_intercept,
        grad=gradient,
        stationarity=stationarity,
        max_iter=remaining,
        tol=tol,
        step0=step0,
        fd_eps=fd_eps,
    )
    if diagnostics is not None:
        diagnostics.update(
            status=res.status,
            rejected=res.status not in {"converged", "max_iter"},
            converged=bool(res.converged),
            solver="prox_grad",
        )
    return res.x


def optimize_extra(
    *,
    X: Array,
    y: Array,
    tau_k: Array,
    comp: ComponentSpec,
    beta_k: Array,
    extra0: Dict[str, Any],
    offset: Array | None = None,
    max_iter: int = 200,
    diagnostics: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Optimize nuisance parameters for a component using SciPy if available.
    If the family has no nuisance params, returns {}.
    """
    family = comp.family
    link = comp.link
    names = family.extra_param_names
    offset_use = np.zeros(np.asarray(y).shape[0], dtype=float) if offset is None else np.asarray(offset, dtype=float)

    if len(names) == 0:
        if diagnostics is not None:
            diagnostics.update(status="no_parameters", rejected=False)
        return {}

    extra_t0 = family.transform_extra(extra0)
    x0 = np.array([float(extra_t0[n]) for n in names], dtype=float)

    bounds_dict = family.bounds_extra()
    bounds = [bounds_dict.get(n, (None, None)) for n in names]
    mu = link.inverse(X @ beta_k + offset_use)

    # def obj(xvec: Array) -> float:
        # extra_t = {n: float(xvec[j]) for j, n in enumerate(names)}
        # extra = family.inverse_transform_extra(extra_t)
        # family.validate_extra(extra)
        # mu = link.inverse(X @ beta_k)
        # return family.component_nll(y=y, mu=mu, extra=extra, weights=tau_k)
    def raw_obj(xvec: Array) -> float:
        try:
            if not np.all(np.isfinite(xvec)):
                return float("inf")
            if np.shape(xvec) != x0.shape or any(
                (lo is not None and value < lo) or (hi is not None and value > hi)
                for value, (lo, hi) in zip(xvec, bounds)
            ):
                return float("inf")
            extra_t = {n: float(xvec[j]) for j, n in enumerate(names)}
            extra = family.inverse_transform_extra(extra_t)
            if not all(np.all(np.isfinite(value)) for value in extra.values()):
                return float("inf")

            # If invalid, punish instead of raising
            family.validate_extra(extra)

            val = family.component_nll(y=y, mu=mu, extra=extra, weights=tau_k)

            # If numeric issues, punish
            if not np.isfinite(val):
                return float("inf")
            return float(val)

        except Exception:
            return float("inf")

    def obj(xvec: Array) -> float:
        value = raw_obj(xvec)
        return value if np.isfinite(value) else 1e300

    old_obj = raw_obj(x0)
    if diagnostics is not None:
        diagnostics.update(status="rejected", rejected=True)
    if not np.isfinite(old_obj):
        return dict(extra0)
    used_fallback = False
    try:
        def analytic_jac(xvec):
            extra = family.inverse_transform_extra(dict(zip(names, xvec)))
            return _analytic_extra_gradient(X=X, y=y, weights=tau_k, comp=comp,
                                            beta=beta_k, extra=extra, offset=offset_use)

        try:
            analytic_jac(x0)
            analytic = True
        except NotImplementedError:
            analytic = False

        if analytic:
            def jac(xvec):
                nonlocal used_fallback
                try:
                    return analytic_jac(xvec) / len(y)
                except NotImplementedError:
                    # This aids optimization only; the certificate never uses FD.
                    used_fallback = True
                    return finite_diff_grad(obj, xvec) / len(y)

            res = minimize(lambda x: obj(x) / len(y), x0=x0, jac=jac, bounds=bounds,
                           method="L-BFGS-B", options={"maxiter": int(max_iter),
                                                       "ftol": 1e-14, "gtol": 1e-8})
        else:
            res = scipy_minimize_box(fun=obj, x0=x0, bounds=bounds, max_iter=max_iter, method="L-BFGS-B")
        new_obj = raw_obj(res.x)
    except Exception:
        return dict(extra0)
    if not np.isfinite(new_obj) or new_obj > old_obj:
        return dict(extra0)

    # extra_t_hat = {n: float(res.x[j]) for j, n in enumerate(names)}
    # extra_hat = family.inverse_transform_extra(extra_t_hat)
    # family.validate_extra(extra_hat)
    # return extra_hat
    try:
        extra_t_hat = {n: float(res.x[j]) for j, n in enumerate(names)}
        extra_hat = family.inverse_transform_extra(extra_t_hat)
        family.validate_extra(extra_hat)
    except Exception:
        # fallback: keep previous valid extra0
        return dict(extra0)
    if diagnostics is not None:
        # A successful GEM step need not fully solve the nuisance subproblem.
        stalled = not res.success and new_obj == old_obj
        diagnostics.update(status="stalled" if stalled else "accepted", rejected=stalled,
                           gradient_source=("mixed" if used_fallback else "analytic")
                           if analytic else "finite_diff")
    return extra_hat



def mstep_component(
    *,
    X: Array,
    y: Array,
    tau_k: Array,
    comp: ComponentSpec,
    beta_k: Array,
    extra_k: Dict[str, Any],
    offset: Array | None = None,
    inner_iter: int = 2,
    diagnostics: Dict[str, Any] | None = None,
) -> Tuple[Array, Dict[str, Any]]:
    """
    Alternating (GEM) updates for (beta_k, extra_k).
    """
    beta_new = np.asarray(beta_k, dtype=float).copy()
    extra_new = dict(extra_k)
    if diagnostics is not None:
        diagnostics.update(rejected=False, steps=[])

    for _ in range(inner_iter):
        beta_info: Dict[str, Any] = {}
        extra_info: Dict[str, Any] = {}
        beta_new = optimize_beta(
            X=X, y=y, tau_k=tau_k, comp=comp,
            beta0=beta_new, extra_k=extra_new, offset=offset,
            max_iter=200, tol=1e-6, step0=1e-2, fd_eps=1e-6,
            diagnostics=beta_info,
        )
        extra_new = optimize_extra(
            X=X, y=y, tau_k=tau_k, comp=comp,
            beta_k=beta_new, extra0=extra_new, offset=offset,
            max_iter=200,
            diagnostics=extra_info,
        )
        if diagnostics is not None:
            diagnostics["steps"].append({"beta": beta_info, "extra": extra_info})
            diagnostics["rejected"] |= bool(beta_info["rejected"] or extra_info["rejected"])

    return beta_new, extra_new
