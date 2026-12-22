"""Paired selection experiment. Data generation, scoring and I/O are outside the clocks."""
import time

import numpy as np

from experiments.revision.inference_study import selection as sel
from experiments.revision.inference_study.balanced_design import sample
from experiments.revision.inference_study.fixed import fit_starts, PRIMARY
from experiments.revision.inference_study.profile_search import choose, costs, mask_key, RULES, search
from experiments.revision.inference_study.support_search import augment
from mixglm.em.responsibilities import compute_responsibilities


NUMERICAL = (FloatingPointError, OverflowError, np.linalg.LinAlgError, RuntimeError)


def state(fit):
    return dict(pi=fit.pi.tolist(), betas=np.asarray(fit.betas).tolist(), extras=fit.extras)


def clock():
    return time.perf_counter(), time.process_time()


def elapsed(start):
    wall, cpu = clock()
    return dict(wall=wall-start[0], cpu=cpu-start[1])


def starts(x, y, comps, seed, count, log, label):
    fits = fit_starts(x, y, comps, seed, count)
    log[label] = [float(f.loglik) if f is not None and f.converged else None for f in fits]
    return sel.best(fits, comps)


def boundary(fit):
    return bool(any(fit.history["stationarity_extra_at_bound"]) or np.min(fit.pi) <= 1e-4)


def collect_paths(x, y, comps, seed, full, record):
    """Phase 1 two-way paths with attempt-level diagnostics for production."""
    dense = np.ones_like(full.betas, dtype=bool)
    empty = dense.copy()
    empty[:, 1:] = False
    null = starts(x, y, sel.restricted_components(comps, empty), seed, PRIMARY,
                  record["starts"], "null")
    if null is None:
        record["issue"] = "no null fit"
        return None
    weights, gradient, _ = sel.freeze_scores(x, y, comps, full, null)
    parents = {}

    def add(mask, fit):
        _, ll = compute_responsibilities(y=y, X=x, components=comps, **sel.state(fit, mask))
        key = sel.key(mask)
        if key not in parents or ll > parents[key][0]:
            parents[key] = (ll, mask, fit)
        return key

    full_key, null_key = add(dense, full), add(empty, null)
    paths = record["paths"] = {}
    for label, w in (("ordinary", np.ones_like(weights)), ("scaled", weights)):
        _, fits = sel.path(x, y, comps, seed, w, gradient, full, null)
        paths[label] = [dict(info, mask=add(sel.support(f), f) if f is not None else None)
                        for info, f in fits]
    pool, diagnostics = {}, {}
    for key, (baseline, mask, parent) in parents.items():
        restricted = sel.restricted_components(comps, mask)
        warm = sel.try_warm(x, y, restricted, seed, parent, mask)
        if key in (full_key, null_key):
            cold = full if key == full_key else null
        else:
            cold = starts(x, y, restricted, seed, 2, record["starts"], key)
        fit = sel.best([warm, cold], restricted)
        diagnostics[key] = dict(warm=warm is not None, feasible=float(baseline))
        if fit is not None and fit.loglik >= baseline-1e-6:
            pool[key] = float(fit.loglik)
            diagnostics[key]["boundary"] = boundary(fit)
            if key == full_key:
                full = fit
    record.update(pool=pool, refits=diagnostics)
    if len(pool) != len(parents) or any(row["mask"] is None for path in paths.values() for row in path):
        record["issue"] = "incomplete path or refit"
        return None
    return full


def rank(ll, n, prefix):
    d = len(next(iter(ll)))
    return {prefix+"_"+k: choose(ll, costs(n, d, k)) for k in RULES}


def merged(pool, other):
    out = dict(pool)
    for key, ll in other.items():
        out[key] = max(out.get(key, -np.inf), ll)
    return out


def run_arm(name, x, y, comps, seed):
    record = dict(starts={}, decisions={})
    begin = clock()
    try:
        full = starts(x, y, comps, seed, PRIMARY, record["starts"], "full")
        record["full_time"] = elapsed(begin)
        if full is None:
            record["issue"] = "no full fit"
        else:
            record.update(full=state(full), full_ll=float(full.loglik), boundary=boundary(full))
            if name == "profile":
                trial = search(x, y, comps, record["full"], seed)
                record["trial"] = trial
                if "issue" in trial:
                    record["issue"] = trial["issue"]
                else:
                    record["decisions"] = trial["decisions"]
            else:
                full = collect_paths(x, y, comps, seed, full, record)
                if full is not None:
                    pool = record["pool"]
                    record["decisions"].update(rank(pool, len(y), "pool"))
                    record["pool_time"] = elapsed(begin)
                    extra = augment(x, y, comps, state(full), pool, seed)
                    record["augmentation"] = extra
                    record["decisions"].update(rank(merged(pool, extra["refits"]), len(y), "previous"))
    except NUMERICAL as exc:
        record["issue"] = f"{type(exc).__name__}: {exc}"
    record["time"] = elapsed(begin)
    return record


def experiment(task, design):
    x, y, comps, target = sample(task, design)
    x.setflags(write=False)
    y.setflags(write=False)
    arms = {}
    for name in task["order"]:
        arms[name] = run_arm(name, x, y, comps, task["seed"])
    baseline, profile = arms["baseline"], arms["profile"]
    decisions = dict(baseline["decisions"], **profile["decisions"])
    result = dict(arms=arms, truth=mask_key(target), decisions=decisions,
                  trial=profile.pop("trial", {}))
    if "previous_bic" in decisions and "profile_bic" in decisions:
        old = merged(baseline["pool"], baseline["augmentation"]["refits"])
        combined = merged(old, result["trial"]["ll"])
        result["combined_ll"] = combined
        decisions.update(rank(combined, len(y), "union"))
    return result
