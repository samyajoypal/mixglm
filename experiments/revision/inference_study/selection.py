"""Fixed-family support recovery, separate from the fixed-model test experiment."""
from dataclasses import replace

import numpy as np

from experiments.revision.inference_study.fixed import fit_one, fit_starts, generate, PRIMARY
from mixglm.em.mstep import _analytic_scores
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.penalties.weighted_lasso import fixed_pilot_score_weights, WeightedLassoPenalty


THRESHOLD = 1e-5
FRACTIONS = (1/256, 1/128, 1/64, 1/32, 1/16, 1/8, 1/4, .5, .75, 1., 1.5, 2.)


def state(fit, mask):
    return dict(pi=fit.pi.copy(), betas=[np.where(m, b, 0.) for m, b in zip(mask, fit.betas)],
                extras=fit.extras)


def freeze_scores(x, y, comps, full, null):
    weights, gradients, moments = [], [], []
    for k, c in enumerate(comps):
        def slope_scores(fit):
            g, _ = _analytic_scores(y=y, eta=x @ fit.betas[k], comp=c, extra=fit.extras[k])
            return g[:, None]*x[:, 1:]
        s = slope_scores(full)
        w = full.responsibilities[:, k]
        weights.append(fixed_pilot_score_weights(s, w))
        moments.append(np.mean(w[:, None]*s*s, axis=0))
        gradients.append(null.responsibilities[:, k] @ slope_scores(null))
    return np.array(weights), np.array(gradients), np.array(moments)


def best(candidates, components):
    def objective(f):
        return f.loglik - sum(c.penalty.value(b[1:]) for c, b in zip(components, f.betas))
    return max((f for f in candidates if f is not None and f.converged),
               key=objective, default=None)


def restricted_components(comps, mask):
    return [replace(c, coef_mask=tuple(m)) for c, m in zip(comps, mask)]


def try_warm(x, y, comps, seed, fit, mask):
    try:
        candidate = fit_one(x, y, comps, seed, 0, warm=state(fit, mask))
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
        return None
    return candidate if candidate.converged else None


def support(fit):
    mask = abs(np.array(fit.betas)) > THRESHOLD
    mask[:, 0] = True
    return mask


def path(x, y, comps, seed, weights, gradient, full, null):
    # This KKT reference is local to the intercept-only solution. It does
    # not guarantee a globally empty support in a non-concave likelihood.
    ref = float(np.max(abs(gradient)/weights))
    if not np.isfinite(ref) or ref <= 0:
        raise ValueError("Invalid null score scale")
    all_free = np.ones_like(weights, dtype=bool)
    all_free = np.column_stack((np.ones(len(comps), bool), all_free))
    by_fraction = {f: [] for f in FRACTIONS}
    for order, start in ((FRACTIONS, full), (FRACTIONS[::-1], null)):
        current = start
        for f in order:
            model = [replace(c, penalty=WeightedLassoPenalty(ref*f, w))
                     for c, w in zip(comps, weights)]
            fitted = try_warm(x, y, model, seed, current, all_free)
            if fitted is not None:
                current = fitted
            by_fraction[f].append(fitted)
    rows = []
    for f, attempts in by_fraction.items():
        model = [replace(c, penalty=WeightedLassoPenalty(ref*f, w))
                 for c, w in zip(comps, weights)]
        chosen = best(attempts, model)
        rows.append((dict(fraction=f, lam=f*ref, success=[v is not None for v in attempts]),
                     chosen))
    return ref, rows


def key(mask):
    return "".join(str(int(v)) for v in mask[:, 1:].ravel())


def metrics(mask, target):
    actual = np.asarray(mask, bool)[:, 1:]
    truth = np.asarray(target, bool)
    tp = int(np.sum(actual & truth))
    fp = int(np.sum(actual & ~truth))
    selected = actual.sum(axis=1)
    return dict(exact=bool(np.array_equal(actual, truth)), active=selected.tolist(),
                empty_component=bool(np.any(selected == 0)), tp=tp, fp=fp,
                sensitivity=tp/int(truth.sum()), fdp=fp/max(1, tp+fp),
                component_tp=(actual & truth).sum(axis=1).tolist(),
                component_fp=(actual & ~truth).sum(axis=1).tolist())


def selection(task):
    seed = task["seed"]
    x, y, comps, scaler, truth = generate(task["dgm"], task["n"], 0, seed, support=True)
    dense = np.ones((len(comps), x.shape[1]), bool)
    empty = dense.copy()
    empty[:, 1:] = False
    intercept = restricted_components(comps, empty)
    full = best(fit_starts(x, y, comps, seed, PRIMARY), comps)
    null = best(fit_starts(x, y, intercept, seed, PRIMARY), intercept)
    if full is None or null is None:
        return dict(issue="missing full or intercept-only fit", truth=truth)
    scales, gradient, moments = freeze_scores(x, y, comps, full, null)
    schemes, parents = {}, {}

    def add(mask, fit):
        # Pool feasible starting points only for an identical unpenalised model.
        initial = state(fit, mask)
        _, ll = compute_responsibilities(y=y, X=x, components=comps, **initial)
        if key(mask) not in parents or ll > parents[key(mask)][0]:
            parents[key(mask)] = (ll, mask, fit)
        return key(mask)

    full_key, null_key = add(dense, full), add(empty, null)
    for method, weights in (("ordinary", np.ones_like(scales)), ("scaled", scales)):
        reference, rows = path(x, y, comps, seed, weights, gradient, full, null)
        path_rows = []
        for row, fitted in rows:
            if fitted is not None:
                row["mask"] = add(support(fitted), fitted)
                row["penalized_loglik"] = float(fitted.loglik)
            path_rows.append(row)
        schemes[method] = dict(reference=reference, path=path_rows)
    refits = {}
    for name, (baseline, mask, parent) in parents.items():
        restricted = restricted_components(comps, mask)
        warm = try_warm(x, y, restricted, seed, parent, mask)
        cold = ([full] if name == full_key else [null] if name == null_key
                else fit_starts(x, y, restricted, seed, 2))
        fit = best([warm, *cold], restricted)
        if fit is None or fit.loglik < baseline-1e-6:
            refits[name] = dict(issue="no certified non-inferior refit")
            continue
        df = int(mask.sum()) + len(comps)-1 + sum(len(c.family.extra_param_names) for c in comps)
        refits[name] = dict(df=df, loglik=float(fit.loglik), bic=float(-2*fit.loglik+df*np.log(len(y))),
                            baseline=float(baseline), pi=fit.pi.tolist(), extras=fit.extras,
                            beta=[scaler.beta_to_original_scale(b).tolist() for b in fit.betas],
                            metrics=metrics(mask, truth["slope_support"]),
                            near_bound=bool(any(fit.history["stationarity_extra_at_bound"])
                                            or np.min(fit.pi) <= 1e-4))
    for scheme in schemes.values():
        rows = scheme["path"]
        keys = {full_key, null_key, *(r["mask"] for r in rows if "mask" in r)}
        available = [k for k in keys if "bic" in refits[k]]
        scheme["complete"] = len(keys) == len(available) and all("mask" in r for r in rows)
        scheme["end_empty"] = rows[-1].get("mask") == null_key
        if available:
            winner = min(available, key=lambda k: (refits[k]["bic"], refits[k]["df"], k))
            scheme["winner"] = winner
            scheme["winning_fractions"] = [r["fraction"] for r in rows if r.get("mask") == winner]
            scheme["upper_only"] = (winner not in (null_key, full_key) and
                                    scheme["winning_fractions"] == [FRACTIONS[-1]])
    return dict(truth=truth, weights=scales.tolist(), moments=moments.tolist(),
                effective_n=full.responsibilities.sum(axis=0).tolist(),
                null_gradient=gradient.tolist(), schemes=schemes, refits=refits,
                full=full_key, intercept_only=null_key)
