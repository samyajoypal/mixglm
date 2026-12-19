"""Local comparison with the same Louis profile search for every candidate.

Select support by EBIC; compare the resulting ordinary BIC and three-fold
log density. Report ordinary BIC support selection as a sensitivity check.
"""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.special import digamma, polygamma
from scipy.optimize import brentq

from experiments.revision.local_pilots import applications as app, continuous_data as data, profile
from experiments.revision.local_pilots.common import components, run, task, seed_for

ps = profile.ps
EXPANDED = (*data.POSITIVE, "loglogistic", "inverse_weibull")
SCREEN = "continuous_v2"


def jobs(root, starts, expanded=False):
    for fold in (3, 0, 1, 2):
        for name, (a, b) in data.PAIRS.items():
            candidates = [(a, b), (a, a), (b, b), (a,), (b,)]
            if expanded:
                if name != "nhanes":
                    continue
                candidates = [m for k in (1, 2) for m in combinations_with_replacement(EXPANDED, k)
                              if m not in candidates]
            for families in candidates:
                label = "-".join((name, str(fold), *families))
                yield task("continuous", label, root=str(root), name=name, fold=fold,
                           families=list(families), starts=starts,
                           fit_seed=seed_for("continuous-screen-v1", name, fold))


def log_moments(name, extra):
    """Mean offset from eta and variance of log Y, for initialisation only."""
    if name == "gamma":
        shape = np.exp(extra["log_shape"])
        return digamma(shape)-np.log(shape), float(polygamma(1, shape))
    s = np.exp(extra["log_sigma"])
    if name == "inverse_weibull":
        return np.euler_gamma*s, np.pi**2*s*s/6
    if name == "loglogistic":
        return 0., np.pi**2*s*s/3
    if name == "lognormal":
        return 0., s*s
    raise ValueError(name)


def exchanges(comps, state, mask):
    names = tuple(c.family.name for c in comps)
    if names in (data.POSITIVE, data.REAL):
        yield from profile.exchanges(comps, state, mask)
        return
    # Match log-scale moments when moving a regression into another family.
    beta = np.array(state["betas"])[::-1].copy()
    extras = []
    for k, name in enumerate(names):
        shift, var = log_moments(names[1-k], state["extras"][1-k])
        if name == "gamma":
            if not polygamma(1, 1e6) <= var <= polygamma(1, 1e-12):
                return
            par = brentq(lambda a: polygamma(1, np.exp(a))-var, np.log(1e-12), np.log(1e6))
            e = {"log_shape": par}
        else:
            unit = log_moments(name, {"log_sigma": 0.})[1]
            e = {"log_sigma": .5*np.log(var/unit)}
        for field, (lo, hi) in comps[k].family.bounds_extra().items():
            if not lo <= e[field] <= hi:
                return
        beta[k, 0] += shift-log_moments(name, e)[0]
        extras.append(e)
    yield mask[::-1], dict(pi=np.asarray(state["pi"])[::-1], betas=beta, extras=extras)


def search(x, y, comps, start, seed):
    """Same deletion path and paired updates for one or two components."""
    k, p = len(comps), x.shape[1]
    idx = profile._build_index(comps, p)
    ids = np.stack([np.arange(b.start+1, b.stop) for b in idx.beta_slices])
    dense = "1"*ids.size
    costs = {rule: ps.costs(len(y), ids.size, rule) for rule in ps.RULES}
    states, ll, failed = {}, {}, []
    masks = lambda key: (np.array(list(key)) == "1").reshape(ids.shape)

    def geometry(key, state):
        return ps.geometry(x, y, comps, state, idx, ids, masks(key))

    def winners():
        return {ps.choose(ll, cost) for cost in costs.values()}

    def refit(key, state, exchange=False):
        if not exchange and (key in ll or key in failed):
            return
        trial = None if state is None else ps.fit_mask(x, y, comps, state, key, seed)
        if trial is None:
            failed.append(key)
        elif key not in ll or trial[0] > ll[key]:
            ll[key], states[key] = trial

    geom = geometry(dense, start)
    if geom is None:
        return {"issue": "unreliable full curvature"}
    point, free, boundary = geom
    states[dense], ll[dense] = start, float(point.loglik)
    loc = np.searchsorted(np.flatnonzero(free), ids.ravel())
    cov = np.linalg.inv(point.info[np.ix_(free, free)])[np.ix_(loc, loc)]
    losses = ps.path(point.theta_hat[ids.ravel()], cov)
    for cost in costs.values():
        key = min(losses, key=lambda a: (losses[a]+cost[a.count("1")], a.count("1"), a))
        refit(key, start)
    if len(set(c.family.name for c in comps)) > 1:
        # Swapping identical families would reproduce the same likelihood.
        for key in sorted(winners()):
            for mask, other in exchanges(comps, states[key], masks(key)):
                refit(ps.mask_key(mask), other, exchange=True)
    visited = set()
    for _ in range(4):
        todo = sorted(winners()-visited)
        if not todo:
            break
        for key in todo:
            visited.add(key)
            geom = geometry(key, states[key])
            if geom is None:
                continue
            r, free, _ = geom
            moves = profile.allocations(r.theta_hat, r.score, r.info, free, ids, masks(key))
            for cost in costs.values():
                delta = {a: loss+cost[a.count("1")]-cost[key.count("1")]
                         for a, loss in moves.items() if a not in ll and a not in failed}
                if delta and min(delta.values()) < -1e-7:
                    refit(min(delta, key=delta.get), states[key])
    return dict(boundary=boundary, failed=failed, ll=ll,
                decisions={rule: ps.choose(ll, cost) for rule, cost in costs.items()},
                states={key: states[key] for key in sorted(winners())})


def experiment(job):
    x, y, held, scaler, meta = data.prepare(Path(job["root"]), job["name"], job["fold"])
    comps = components(job["families"])
    seed = job["fit_seed"]
    out = dict(data=meta)
    problem = profile._recession_issue(x, y, comps[0].family.support.kind)
    if problem:
        return dict(out, issue=problem)
    fits = app.starts(x, y, comps, seed, job["starts"])
    out["starts"] = [f.loglik if f is not None else None for f in fits]
    full = app.pair.sel.best(fits, comps)
    if full is None:
        return dict(out, issue="no converged full fit")

    idx = profile._build_index(comps, x.shape[1])
    ids = np.stack([np.arange(b.start+1, b.stop) for b in idx.beta_slices])

    def describe(state, key, ll):
        stats = app.describe(state, key, comps, scaler, meta, held)
        mask = (np.array(list(key)) == "1").reshape(ids.shape)
        audit = ps.geometry(x, y, comps, state, idx, ids, mask)
        if audit is not None and abs(audit[0].loglik-ll) > 1e-6:
            raise ValueError("Selected likelihood mismatch")
        df = len(idx.names)-key.count("0")
        return dict(stats, df=df, ll=ll, bic=-2*ll+df*np.log(len(y)),
                    issues=audit[2] if audit is not None else ["unreliable curvature or score"])

    state = app.pair.state(full)
    out["full"] = describe(state, "1"*ids.size, full.loglik)
    result = search(x, y, comps, state, seed)
    if "issue" in result:
        return dict(out, issue=result["issue"])
    states = result.pop("states")
    out["search"] = result
    for rule, key in result["decisions"].items():
        out[rule] = describe(states[key], key, result["ll"][key])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    raw = [args.folder/f for files in data.FILES.values() for f in files]
    code = [__file__, data.__file__, app.__file__, profile.__file__, ps.__file__,
            app.fixed.__file__, app.pair.sel.__file__, app.prep.__file__]
    folder = SCREEN+("_expanded" if args.expanded else "")
    run(args.folder/folder, list(jobs(args.folder, args.starts, args.expanded)), experiment, args.workers,
        [*raw, *code, *sorted(Path("src/mixglm").rglob("*.py"))])
