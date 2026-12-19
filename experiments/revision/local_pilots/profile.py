"""State-preserving support search for the bounded pair and empirical mixtures."""
from itertools import product

import numpy as np
from scipy.special import expit

from experiments.revision.inference_study import profile_search as ps
from mixglm.inference.louis import _build_index
from mixglm.inference.vectorized import _recession_issue


def allocations(theta, score, info, free, ids, mask):
    """Price all subsets of each predictor's K slopes, profiling other free parameters."""
    if len(mask) == 2:
        return ps.changes(theta, score, info, free, ids, mask)
    result = {}
    for j, slopes in enumerate(ids.T):
        other = free.copy()
        other[slopes] = False
        cross = info[np.ix_(slopes, other)]
        solve = np.linalg.solve(info[np.ix_(other, other)], np.column_stack((cross.T, score[other])))
        block = info[np.ix_(slopes, slopes)] - cross @ solve[:, :-1]
        if not ps.stable(block):
            continue
        cov = np.linalg.inv(block)
        centre = theta[slopes] + cov @ (score[slopes]-cross @ solve[:, -1])
        losses = {}
        for active in product((False, True), repeat=len(slopes)):
            excluded = ~np.array(active)
            a = centre[excluded]
            losses[active] = float(a @ np.linalg.solve(cov[np.ix_(excluded, excluded)], a)) if a.size else 0.
        original = tuple(mask[:, j])
        for active, loss in losses.items():
            if active != original:
                trial = mask.copy()
                trial[:, j] = active
                result[ps.mask_key(trial)] = loss-losses[original]
    return result


def exchanges(comps, state, mask):
    names = tuple(c.family.name for c in comps)
    if names == ("beta", "logit_normal"):
        # Local delta-method variance matching at the centred predictor, for starts only.
        beta = np.asarray(state["betas"])[::-1].copy()
        p, q = expit(beta[:, 0])
        phi = np.exp(state["extras"][0]["log_phi"])
        sigma = np.exp(state["extras"][1]["log_sigma"])
        new_phi = max(.1, 1/(p*(1-p)*sigma**2)-1)
        new_sigma = 1/np.sqrt((phi+1)*q*(1-q))
        start = dict(pi=state["pi"][::-1], betas=beta,
                     extras=[dict(log_phi=np.log(new_phi)), dict(log_sigma=np.log(new_sigma))])
        yield mask[::-1], start
    elif len(names) == 2:
        yield mask[::-1], ps.exchange(comps, state)
    elif names == ("gaussian", "gaussian", "student_t"):
        # Exchange each Gaussian in turn with the t. The two Gaussian slots are equivalent.
        for j in (0, 1):
            order = [0, 1, 2]
            order[j], order[2] = 2, j
            extras = list(state["extras"])
            extras[j] = dict(log_sigma2=2*state["extras"][2]["log_sigma"])
            extras[2] = dict(log_sigma=.5*state["extras"][j]["log_sigma2"], log_nu_m2=np.log(4.))
            yield mask[order], dict(pi=np.asarray(state["pi"])[order],
                                    betas=np.asarray(state["betas"])[order], extras=extras)
    else:
        raise ValueError(f"No exchange rule for {names}")


def search(x, y, comps, full, seed, rounds=4):
    k, p = len(comps), x.shape[1]
    if k not in (2, 3) or p < 2 or not np.all(x[:, 0] == 1):
        raise ValueError("Expected two or three components with an intercept")
    issue = _recession_issue(x, y, comps[0].family.support.kind)
    if issue:
        return dict(issue=issue)
    idx = _build_index(comps, p)
    ids = np.stack([np.arange(b.start+1, b.stop) for b in idx.beta_slices])
    all_on = np.ones_like(ids, bool)
    full_key = ps.mask_key(all_on)
    geom = ps.geometry(x, y, comps, full, idx, ids, all_on)
    if geom is None:
        return dict(issue="unreliable full curvature")
    r, free, boundary = geom
    price = {rule: ps.costs(len(y), ids.size, rule) for rule in ps.RULES}
    states, ll = {full_key: full}, {full_key: float(r.loglik)}
    proposals, failed = {}, []
    loc = np.searchsorted(np.flatnonzero(free), ids.ravel())
    curvature = {"observed": r.info}
    if k == 2:
        curvature["conditional"] = ps._conditional_info(x, y, comps, full, idx)
    for label, h in curvature.items():
        h = h[np.ix_(free, free)]
        if not ps.stable(h):
            continue
        path = ps.path(r.theta_hat[ids.ravel()], np.linalg.inv(h)[np.ix_(loc, loc)])
        for rule, cost in price.items():
            proposals[label+"_"+rule] = min(path, key=lambda a:
                (path[a]+cost[a.count("1")], a.count("1"), a))

    def mask(key):
        return (np.array(list(key)) == "1").reshape(k, p-1)

    def attempt(key, start, exchange=False):
        if not exchange and (key in ll or key in failed):
            return
        fit = ps.fit_mask(x, y, comps, start, key, seed) if start is not None else None
        if fit is None:
            failed.append(key)
        elif key not in ll or fit[0] > ll[key]:
            ll[key], states[key] = fit

    def winners():
        return {ps.choose(ll, cost) for cost in price.values()}

    for rule in ps.RULES:
        attempt(proposals["observed_"+rule], full)
    initial = dict(ll)
    for parent in sorted(winners()):
        for target, start in exchanges(comps, states[parent], mask(parent)):
            attempt(ps.mask_key(target), start, exchange=True)
    exchanged = dict(ll)
    visited = set()
    for _ in range(rounds):
        todo = sorted(winners()-visited)
        if not todo:
            break
        for parent in todo:
            visited.add(parent)
            active = mask(parent)
            geom = ps.geometry(x, y, comps, states[parent], idx, ids, active)
            if geom is None:
                continue
            point, allowed, _ = geom
            moves = allocations(point.theta_hat, point.score, point.info, allowed, ids, active)
            for cost in price.values():
                predicted = {a: d+cost[a.count("1")]-cost[parent.count("1")]
                             for a, d in moves.items() if a not in ll and a not in failed}
                if predicted and min(predicted.values()) < -1e-7:
                    attempt(min(predicted, key=predicted.get), states[parent])
    decisions = {rule: ps.choose(ll, cost) for rule, cost in price.items()}
    return dict(boundary=boundary, proposals=proposals, failed=failed, initial=initial,
                exchanged=exchanged, ll=ll, decisions=decisions,
                states={key: states[key] for key in sorted(winners())})
