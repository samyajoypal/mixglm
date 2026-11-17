"""Guarded joint observed-objective optimization with analytical first derivatives."""
from copy import deepcopy

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from mixglm.em.mstep import _analytic_scores
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.weighted_lasso import WeightedLassoPenalty
from mixglm.penalties.ridge import RidgePenalty
from mixglm.penalties.elastic_net import ElasticNetPenalty


def penalty_parts(penalty, p):
    l1, l2 = np.zeros(p), np.zeros(p)
    if type(penalty) is NoPenalty:
        pass
    elif type(penalty) is LassoPenalty:
        l1[1:] = penalty.lam
    elif type(penalty) is WeightedLassoPenalty:
        l1[1:] = penalty.lam * np.asarray(penalty.weights)
    elif type(penalty) is RidgePenalty:
        l2[1:] = penalty.lam
    elif type(penalty) is ElasticNetPenalty:
        l1[1:] = penalty.lam * penalty.l1_ratio
        l2[1:] = penalty.lam * (1 - penalty.l1_ratio)
    else:
        raise NotImplementedError("unsupported_penalty")
    return l1, l2


class ObservedObjective:
    """L1 splitting, transformed nuisances, and lower-bounded softmax weights.

    The split objective is equivalent to the original penalty after minimizing
    over each nonnegative pair. Acceptance and certification always use the
    original unsplit coefficients and original simplex coordinates.
    """

    def __init__(self, y, X, components, pi, betas, extras, offset, min_pi):
        self.y, self.X = np.asarray(y), np.asarray(X)
        self.components, self.offset, self.min_pi = components, offset, min_pi
        self.n, self.p = self.X.shape
        self.K = len(components)
        self.mass = 1 - self.K * min_pi
        self.blocks, self.bounds = [], []
        pi = np.asarray(pi, dtype=float)
        if (self.K < 1 or not np.isfinite(min_pi) or min_pi < 0 or self.mass <= 0
                or pi.shape != (self.K,) or not np.all(np.isfinite(pi))
                or np.any(pi < min_pi) or not np.isclose(pi.sum(), 1., rtol=0., atol=1e-12)):
            raise ValueError("Invalid lower-bounded simplex state.")
        self.free_pi = np.flatnonzero(pi > min_pi)
        if not len(self.free_pi):
            raise ValueError("The simplex needs at least one weight above min_pi.")
        self.n_mix = len(self.free_pi) - 1
        weights = (pi[self.free_pi] - min_pi) / self.mass
        x = list(np.log(weights[:-1]) - np.log(weights[-1]))
        self.bounds.extend([(None, None)] * self.n_mix)
        for comp, beta, extra in zip(components, betas, extras):
            l1, l2 = penalty_parts(comp.penalty, self.p)
            free = np.ones(self.p, dtype=bool) if comp.coef_mask is None else np.asarray(comp.coef_mask, dtype=bool)
            coordinates = []
            for j in np.flatnonzero(free):
                pos = len(x)
                if l1[j] > 0:
                    x.extend([max(beta[j], 0.), max(-beta[j], 0.)])
                    self.bounds.extend([(0., None), (0., None)])
                    coordinates.append((j, pos, pos + 1))
                else:
                    x.append(beta[j])
                    self.bounds.append((None, None))
                    coordinates.append((j, pos, None))
            transformed = comp.family.transform_extra(extra)
            nuisance = []
            for name in comp.family.extra_param_names:
                nuisance.append((name, len(x)))
                x.append(transformed[name])
                self.bounds.append(comp.family.bounds_extra().get(name, (None, None)))
            self.blocks.append((coordinates, nuisance, l1, l2))
        self.x0 = np.asarray(x, dtype=float)
        self.best_value, self.best_x = float("inf"), None
        self.evaluations = 0

    def unpack(self, x):
        weights = np.zeros(self.K)
        weights[self.free_pi] = softmax(np.r_[x[:self.n_mix], 0.])
        pi = self.min_pi + self.mass * weights
        betas, extras = [], []
        for comp, (coordinates, nuisance, _, _) in zip(self.components, self.blocks):
            beta = np.zeros(self.p)
            for j, pos, neg in coordinates:
                beta[j] = x[pos] if neg is None else x[pos] - x[neg]
            betas.append(beta)
            extras.append(comp.family.inverse_transform_extra({name: x[pos] for name, pos in nuisance}))
        return pi, betas, extras, weights

    def value_gradient(self, x):
        self.evaluations += 1
        try:
            pi, betas, extras, weights = self.unpack(x)
            logpdf, scores = [], []
            for comp, beta, extra in zip(self.components, betas, extras):
                eta = self.X @ beta + self.offset
                scores.append(_analytic_scores(y=self.y, eta=eta, comp=comp, extra=extra))
                logpdf.append(comp.family.loglik_component(self.y, comp.link.inverse(eta), extra))
            with np.errstate(divide="ignore"):
                weighted = np.column_stack(logpdf) + np.log(pi)
            normalizer = logsumexp(weighted, axis=1)
            tau = np.exp(weighted - normalizer[:, None])
            nll = -float(np.sum(normalizer))
            value, actual_value = nll, nll
            gradient = np.zeros_like(x)
            # This form also handles exact zero weights without tau/pi = 0/0.
            fraction = np.divide(self.mass * weights, pi, out=np.zeros(self.K), where=pi > 0)
            weighted_counts = fraction * np.sum(tau, axis=0)
            gradient[:self.n_mix] = (
                weights * np.sum(weighted_counts) - weighted_counts
            )[self.free_pi[:-1]]
            for k, (comp, block) in enumerate(zip(self.components, self.blocks)):
                coordinates, nuisance, l1, l2 = block
                beta = betas[k]
                gb = -(self.X.T @ (tau[:, k] * scores[k][0])) + l2 * beta
                value += .5 * np.sum(l2 * beta * beta)
                actual_value += comp.penalty.value(beta[1:])
                for j, pos, neg in coordinates:
                    if neg is None:
                        gradient[pos] = gb[j]
                    else:
                        value += l1[j] * (x[pos] + x[neg])
                        gradient[pos], gradient[neg] = gb[j] + l1[j], -gb[j] + l1[j]
                ge = -(tau[:, k] @ scores[k][1])
                for j, (_, pos) in enumerate(nuisance):
                    gradient[pos] = ge[j]
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                raise FloatingPointError("nonfinite observed objective")
            if actual_value < self.best_value:
                self.best_value, self.best_x = actual_value, x.copy()
            return value / self.n, gradient / self.n
        except (ValueError, FloatingPointError, OverflowError, NotImplementedError):
            return float("inf"), np.zeros_like(x)


def _polish_weights(*, y, X, components, pi, betas, extras, offset, min_pi, max_iter):
    """Convex fixed-density solve on all excess weights, including active ones."""
    K = len(pi)
    if K == 1 or max_iter == 0:
        return pi.copy(), 0, 0
    mass = 1. - K * min_pi
    q0 = (pi - min_pi) / mass
    q0 /= q0.sum()
    logpdf = np.column_stack([
        comp.family.loglik_component(y, comp.link.inverse(X @ beta + offset), extra)
        for comp, beta, extra in zip(components, betas, extras)
    ])
    evaluations = 0

    def value_gradient(q):
        nonlocal evaluations
        evaluations += 1
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            normalizer = logsumexp(logpdf + np.log(min_pi + mass * q), axis=1)
            value = -float(np.mean(normalizer))
            gradient = -mass * np.mean(np.exp(logpdf - normalizer[:, None]), axis=0)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return float("inf"), np.zeros(K)
        return value, gradient

    initial, _ = value_gradient(q0)
    if not np.isfinite(initial):
        return pi.copy(), 0, evaluations
    result = minimize(value_gradient, q0, method="SLSQP", jac=True,
                      bounds=[(0., 1.)] * K,
                      constraints={"type": "eq", "fun": lambda q: q.sum() - 1.,
                                   "jac": lambda q: np.ones(K)},
                      options={"maxiter": max_iter, "ftol": 1e-14})
    used = int(result.nit)
    q = np.asarray(result.x)
    roundoff = 64 * np.finfo(float).eps * K
    if (q.shape != (K,) or not np.all(np.isfinite(q)) or np.any(q < -roundoff)
            or np.any(q > 1. + roundoff) or abs(q.sum() - 1.) > roundoff):
        return pi.copy(), used, evaluations
    q = np.maximum(q, 0.)
    q /= q.sum()
    snapped = np.where(q <= roundoff, 0., q)
    snapped /= snapped.sum()
    # Snap only roundoff-size excess mass, and still require nonworsening.
    for candidate in (snapped, q):
        if value_gradient(candidate)[0] <= initial:
            return min_pi + mass * candidate, used, evaluations
    return pi.copy(), used, evaluations


def polish_observed(*, y, X, components, pi, betas, extras, offset, min_pi,
                    tolerance, max_iter, certify):
    """Alternate simplex faces under one shared solver-iteration budget.

    Weight-only SLSQP can enter or release bounds; the joint L-BFGS-B solve
    keeps the current active face exact. Weight solves use at most 50 iterations;
    active-face joint batches use at most 200. Interior solves keep their
    curvature through the remaining budget. All retained changes guard the
    original objective.
    Deadline exceptions propagate to the caller; no separate timer is installed.
    """
    if not np.isfinite(max_iter) or int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    current = (np.asarray(pi, dtype=float).copy(), deepcopy(betas), deepcopy(extras))
    diagnostics = {"attempted": 1., "iterations": 0., "evaluations": 0., "certified": 0.,
                   "weight_iterations": 0., "joint_iterations": 0.}

    def original_value(candidate):
        diagnostics["evaluations"] += 1
        try:
            pp, pb, pe = candidate
            _, ll = compute_responsibilities(y=y, X=X, components=components,
                                             pi=pp, betas=pb, extras=pe, offset=offset)
            return -ll + sum(c.penalty.value(b[1:]) for c, b in zip(components, pb))
        except (ValueError, FloatingPointError, OverflowError, NotImplementedError):
            return float("inf")

    problem = ObservedObjective(y, X, components, *current, offset, min_pi)
    initial_value, _ = problem.value_gradient(problem.x0)
    diagnostics["evaluations"] += problem.evaluations
    value = original_value(current)
    if not np.isfinite(initial_value) or not np.isfinite(value):
        return current, diagnostics
    if certify(*current):
        diagnostics["certified"] = 1.
        return current, diagnostics
    remaining, stalled = int(max_iter), 0
    while remaining > 0 and stalled < 3:
        before_value, before_remaining = value, remaining
        pp, used, evaluations = _polish_weights(y=y, X=X, components=components,
            pi=current[0], betas=current[1], extras=current[2], offset=offset,
            min_pi=min_pi, max_iter=min(50, remaining))
        remaining -= used
        diagnostics["weight_iterations"] += used
        diagnostics["iterations"] += used
        diagnostics["evaluations"] += evaluations
        candidate = (pp, current[1], current[2])
        candidate_value = original_value(candidate)
        if np.isfinite(candidate_value) and candidate_value <= value:
            current, value = candidate, candidate_value
            if certify(*current):
                diagnostics["certified"] = 1.
                return current, diagnostics
        if remaining <= 0:
            break

        problem = ObservedObjective(y, X, components, *current, offset, min_pi)
        initial_value, _ = problem.value_gradient(problem.x0)
        if not np.isfinite(initial_value) or problem.x0.size == 0:
            diagnostics["evaluations"] += problem.evaluations
            break
        certified_x = None
        callback_iterations = 0

        def candidate_at(x):
            if np.shape(x) != problem.x0.shape or not np.all(np.isfinite(x)) or any(
                (lo is not None and v < lo) or (hi is not None and v > hi)
                for v, (lo, hi) in zip(x, problem.bounds)
            ):
                return None, float("inf")
            candidate = problem.unpack(x)[:3]
            return candidate, original_value(candidate)

        def check_iterate(x):
            nonlocal callback_iterations, certified_x
            callback_iterations += 1
            if callback_iterations % 10 == 0:
                candidate, candidate_value = candidate_at(x)
                if candidate is not None and candidate_value <= value and certify(*candidate):
                    certified_x = x.copy()
                    raise StopIteration

        budget = min(200, remaining) if len(problem.free_pi) < problem.K else remaining
        result = minimize(problem.value_gradient, problem.x0, method="L-BFGS-B", jac=True,
                          bounds=problem.bounds, callback=check_iterate,
                          options={"maxiter": budget, "ftol": 0.,
                          "gtol": min(1e-8, tolerance * .01), "maxls": 50, "maxcor": 20,
                          "maxfun": max(100, budget * 30)})
        used = int(getattr(result, "nit", 0))
        diagnostics["iterations"] += used
        diagnostics["joint_iterations"] += used
        diagnostics["evaluations"] += problem.evaluations
        remaining -= used
        retained, retained_value = current, value
        # An endpoint may certify on an objective tie even when best_x cannot.
        for x in (certified_x, result.x, problem.best_x):
            if x is None:
                continue
            candidate, candidate_value = candidate_at(x)
            if candidate is None or not np.isfinite(candidate_value) or candidate_value > value:
                continue
            if certify(*candidate):
                diagnostics["certified"] = 1.
                return candidate, diagnostics
            if candidate_value <= retained_value:
                retained, retained_value = candidate, candidate_value
        current, value = retained, retained_value
        stalled = stalled + 1 if value >= before_value or remaining == before_remaining else 0
    return current, diagnostics
