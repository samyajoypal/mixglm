"""Fixed-family support recovery, separate from the fixed-model test experiment."""
from dataclasses import replace

import numpy as np

from experiments.revision.inference_study.fixed import fit_one
from mixglm.em.mstep import _analytic_scores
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
