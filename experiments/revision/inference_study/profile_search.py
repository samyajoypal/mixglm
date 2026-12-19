"""Two-component slope search by quadratic deletion and profiled allocation moves."""
from itertools import product
from math import comb, log

import numpy as np

from experiments.revision.inference_study.fixed import fit_one, FLOOR
from experiments.revision.inference_study.selection import restricted_components
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index
from mixglm.inference.vectorized import _derivatives, _recession_issue


RULES = ("bic", "ebic")


def costs(n, d, rule):
    if rule not in RULES or n < 2:
        raise ValueError("Invalid criterion or sample size")
    return np.array([s*log(n) + (2*log(comb(d, s)) if rule == "ebic" else 0.)
                     for s in range(d+1)])


def choose(ll, cost):
    return min(ll, key=lambda a: (-2*ll[a]+cost[a.count("1")], a.count("1"), a))


def mask_key(mask):
    return "".join(np.asarray(mask, int).ravel().astype(str))


def path(beta, cov):
    """Best quadratic fit on each mask of one nested backward path."""
    m, v = beta.copy(), cov.copy()
    np.linalg.cholesky(v)
    if not np.isfinite(v).all() or not np.isfinite(m).all():
        raise ValueError("Non-finite slope information")
    active = np.ones(len(m), bool)
    losses = {mask_key(active): 0.}
    loss = 0.
    while active.any():
        ids = np.flatnonzero(active)
        j = ids[np.argmin(m[ids]**2 / v.diagonal()[ids])]
        loss += m[j]**2/v[j, j]
        col = v[:, j].copy()
        m -= col * (m[j]/v[j, j])
        v -= np.outer(col, col)/v[j, j]
        active[j] = False
        losses[mask_key(active)] = float(loss)
    return losses


def _conditional_info(x, y, comps, state, idx):
    """Expected complete-data curvature, for the missing-information ablation only."""
    w, _ = compute_responsibilities(X=x, y=y, components=comps, **state)
    info = np.zeros((len(idx.names), len(idx.names)))
    p = state["pi"][0]
    info[0, 0] = len(y)*p*(1-p)
    for k, c in enumerate(comps):
        b, e = idx.beta_slices[k], idx.extra_slices[k]
        mu = c.link.inverse(x @ state["betas"][k])
        _, h = _derivatives(c.family, y, mu, state["extras"][k])
        h *= -w[:, k, None, None]
        info[b, b] = x.T @ (x*h[:, 0, 0, None])
        info[b, e] = x.T @ h[:, 0, 1:]
        info[e, b] = info[b, e].T
        info[e, e] = h[:, 1:, 1:].sum(axis=0)
    return info


def stable(a):
    eig = np.linalg.eigvalsh(a)
    return eig[0] > 0 and eig[-1]/eig[0] < 1e12


def geometry(x, y, comps, state, idx, ids, mask):
    # Evaluate ambient derivatives with the omitted coefficients exactly zero.
    # Only the free score must vanish at a restricted optimum.
    r = vectorized_louis(X=x, y=y, components=comps, min_pi=FLOOR,
                         information_only=True, **state)
    if np.any(r.theta_hat[ids[~mask]] != 0.):
        raise ValueError("A constrained slope is not zero")
    free = np.ones(len(r.score), bool)
    free[ids[~mask]] = False
    boundary = []
    for k, c in enumerate(comps):
        for i, key in enumerate(c.family.extra_param_names):
            problem = f"component {k}: {key} near boundary"
            if problem in r.issues:
                # Conditional search only. Actual refits reoptimise these coordinates.
                free[idx.extra_slices[k].start+i] = False
                boundary.append(problem)
    problems = set(r.issues) - set(boundary) - {"not stationary"}
    if problems or r.restrictions or np.max(abs(r.score[free])) > 1e-5*len(y):
        return None
    block = r.info[np.ix_(free, free)]
    if not stable(block) or r.score[free] @ np.linalg.solve(block, r.score[free]) > 1e-4:
        return None
    return r, free, boundary


def changes(theta, score, info, free, ids, mask):
    """Profile all other free parameters, jointly changing both slots for one predictor."""
    options = {}
    for pair, at in zip(ids.T, np.arange(mask.size).reshape(mask.shape).T):
        rest = free.copy()
        rest[pair] = False
        cross = info[np.ix_(pair, rest)]
        block = info[np.ix_(rest, rest)]
        solution = np.linalg.solve(block, np.column_stack((cross.T, score[rest])))
        h = info[np.ix_(pair, pair)] - cross @ solution[:, :2]
        if not stable(h):
            continue
        g = score[pair] - cross @ solution[:, 2]
        centre = theta[pair] + np.linalg.solve(h, g)
        cov = np.linalg.inv(h)
        # Cost relative to the unconstrained two-coordinate quadratic minimum.
        loss = {(True, True): 0., (False, False): centre @ h @ centre,
                (True, False): centre[1]**2/cov[1, 1],
                (False, True): centre[0]**2/cov[0, 0]}
        before = tuple(mask.ravel()[at])
        for after in product((False, True), repeat=2):
            if after == before:
                continue
            trial = mask.copy()
            trial.flat[at] = after
            options[mask_key(trial)] = float(loss[after]-loss[before])
    return options


def fit_mask(x, y, comps, state, key, seed):
    active = (np.array(list(key)) == "1").reshape(len(comps), -1)
    mask = np.column_stack((np.ones(len(comps), bool), active))
    start = dict(state, betas=list(np.where(mask, state["betas"], 0.)))
    _, ll = compute_responsibilities(y=y, X=x, components=comps, **start)
    try:
        fit = fit_one(x, y, restricted_components(comps, mask), seed, 0, warm=start)
    except (RuntimeError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None
    if not fit.converged or not np.isfinite(fit.loglik) or fit.loglik < ll-1e-6:
        return None
    return float(fit.loglik), dict(pi=fit.pi, betas=fit.betas, extras=fit.extras)


def exchange(comps, state):
    """Alternative basin, not a relabelling. Family slots stay fixed."""
    names = tuple(c.family.name for c in comps)
    beta = np.array(state["betas"])[::-1].copy()
    a, b = state["extras"]
    if names == ("gaussian", "student_t"):
        # Match the central scales; start the new t away from both df bounds.
        extras = [dict(log_sigma2=2*b["log_sigma"]),
                  dict(log_sigma=.5*a["log_sigma2"], log_nu_m2=log(4.))]
    elif names == ("gamma", "lognormal"):
        # Match means and squared coefficients of variation for these two links.
        sigma2 = np.exp(2*b["log_sigma"])
        if sigma2 > 25:
            return None
        logvar = np.logaddexp(0., -a["log_shape"])
        beta[:, 0] += [.5*sigma2, -.5*logvar]
        extras = [dict(log_shape=-log(np.expm1(sigma2))), dict(log_sigma=.5*log(logvar))]
    elif names == ("poisson", "nb2"):
        extras = [{}, dict(log_alpha=log(.1))]
    else:
        raise ValueError("No exchange initialisation for this pair")
    for spec, extra in zip(comps, extras):
        for key, (lo, hi) in spec.family.bounds_extra().items():
            if (lo is not None and extra[key] < lo) or (hi is not None and extra[key] > hi):
                return None
    return dict(pi=np.asarray(state["pi"])[::-1].copy(), betas=list(beta), extras=extras)


def search(x, y, comps, full, seed, rounds=4):
    """Standalone search. The lasso candidates and generating slopes are not inputs."""
    if len(comps) != 2 or x.shape[1] < 2 or not (x[:, 0] == 1).all():
        raise ValueError("Expected two components and a first-column intercept")
    issue = _recession_issue(x, y, comps[0].family.support.kind)
    if issue:
        return dict(issue=issue)
    idx = _build_index(comps, x.shape[1])
    ids = np.array([np.arange(b.start+1, b.stop) for b in idx.beta_slices])
    active = np.ones_like(ids, bool)
    geom = geometry(x, y, comps, full, idx, ids, active)
    if geom is None:
        return dict(issue="unreliable full curvature")
    r, free, boundary = geom
    price = {rule: costs(len(y), ids.size, rule) for rule in RULES}
    full_key = mask_key(active)
    states, ll = {full_key: full}, {full_key: float(r.loglik)}
    selections, failures = {}, []
    loc = np.searchsorted(np.flatnonzero(free), ids.ravel())
    for label, h in [("observed", r.info), ("conditional", _conditional_info(x, y, comps, full, idx))]:
        h = h[np.ix_(free, free)]
        if not stable(h):
            continue
        v = np.linalg.inv(h)[np.ix_(loc, loc)]
        losses = path(r.theta_hat[ids.ravel()], v)
        for rule, cost in price.items():
            selections[label+"_"+rule] = min(losses, key=lambda a:
                (losses[a]+cost[a.count("1")], a.count("1"), a))

    def attempt(key, parent):
        if key in ll or key in failures:
            return
        fit = fit_mask(x, y, comps, states[parent], key, seed)
        if fit is None:
            failures.append(key)
        else:
            ll[key], states[key] = fit

    for rule in RULES:
        attempt(selections["observed_"+rule], full_key)
    start = dict(ll)
    transfers = []
    for parent in sorted({choose(start, c) for c in price.values()}):
        trial = exchange(comps, states[parent])
        target = mask_key((np.array(list(parent)) == "1").reshape(ids.shape)[::-1])
        fit = None if trial is None else fit_mask(x, y, comps, trial, target, seed)
        transfers.append(dict(parent=parent, target=target, ll=fit[0] if fit else None))
        if fit is not None and fit[0] > ll.get(target, -np.inf):
            ll[target], states[target] = fit
    exchanged = dict(ll)
    visited = set()
    for _ in range(rounds):
        parents = sorted({choose(ll, c) for c in price.values()} - visited)
        if not parents:
            break
        for key in parents:
            visited.add(key)
            mask = (np.array(list(key)) == "1").reshape(ids.shape)
            geom = geometry(x, y, comps, states[key], idx, ids, mask)
            if geom is None:
                continue
            point, allowed, _ = geom
            moves = changes(point.theta_hat, point.score, point.info, allowed, ids, mask)
            for cost in price.values():
                predicted = {a: d+cost[a.count("1")]-cost[key.count("1")]
                             for a, d in moves.items() if a not in ll and a not in failures}
                if predicted and min(predicted.values()) < -1e-7:
                    attempt(min(predicted, key=predicted.get), key)
    for rule, cost in price.items():
        selections["initial_"+rule] = choose(start, cost)
        selections["exchange_"+rule] = choose(exchanged, cost)
        selections["profile_"+rule] = choose(ll, cost)
    return dict(decisions=selections, ll=ll, initial_ll=start, failed=failures,
                transfers=transfers, exchanged_ll=exchanged,
                conditional_boundary=boundary, visited=sorted(visited))
