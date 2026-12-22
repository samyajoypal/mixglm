"""Fitting and out-of-sample prediction for single regressions and pairs."""
import numpy as np
from scipy.special import logsumexp

from experiments.revision import prepare_revision_inputs as prep
from experiments.revision.inference_study import fixed, paired_selection as pair
from mixglm.em.responsibilities import log_component_terms


def evaluate(held, comps, state):
    x, y, groups = held
    ll = logsumexp(log_component_terms(y=y, X=x, components=comps, **state), axis=1)
    means = [c.family.mean_from_mu(c.link.inverse(x @ b), extra)
             for c, b, extra in zip(comps, state["betas"], state["extras"])]
    # Marginal predictions must not condition on the held-out outcome.
    pred = np.asarray(state["pi"]) @ np.asarray(means)
    errors = (y-pred)**2
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1/counts[idx]
    return dict(log_score=ll.mean(), rmse=np.sqrt(errors.mean()),
                participant_log_score=np.average(ll, weights=weights),
                participant_rmse=np.sqrt(np.average(errors, weights=weights)))


def starts(x, y, comps, seed, count):
    k = len(comps)
    if k == 2:
        return fixed.fit_starts(x, y, comps, seed, count)
    fits = []
    for j in range(count if k > 1 else 1):
        init = ("quantile_glm" if j < k else "kmeans_glm") if j < 2*k else "random"
        try:
            fit = fixed.fit_pem(y=y, X=x, components=comps, seed=prep.seed_for(seed, "fit", j),
                                init=init, cluster_order=np.roll(np.arange(k), j % k).tolist(),
                                min_pi=fixed.FLOOR, joint_polish=True, polish_after=5,
                                polish_max_iter=1000, max_iter=100, stationarity_tol=1e-6,
                                n_starts=1, compute_icl=False)
        except pair.NUMERICAL:
            fit = None
        fits.append(fit if fit is not None and fit.converged else None)
    return fits


def describe(state, key, comps, scaler, data, held):
    # For display only, order repeated Gaussians by fitted scale, not by arbitrary slot.
    order = list(range(len(comps)))
    if [c.family.name for c in comps[:2]] == ["gaussian", "gaussian"]:
        ids = [i for i in order if comps[i].family.name == "gaussian"]
        order[:len(ids)] = sorted(ids, key=lambda i: state["extras"][i]["log_sigma2"])
    active = np.array(list(key)).reshape(len(comps), -1) == "1"
    rows = []
    for i in order:
        coef = scaler.beta_to_original_scale(np.asarray(state["betas"][i]))
        if np.any(coef[1:][~active[i]] != 0):
            raise ValueError("Nonzero masked slope")
        rows.append(dict(family=comps[i].family.name, slot=i, weight=state["pi"][i],
                         extras=state["extras"][i], coefficients=dict(zip(data["columns"], coef)),
                         active=list(np.asarray(data["columns"][1:])[active[i]])))
    return dict(components=rows, scores=evaluate(held, comps, state) if held is not None else None)
