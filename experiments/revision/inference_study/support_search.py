"""Exploratory support search at fixed families. No simulation truth is used."""
import numpy as np

from experiments.revision.inference_study.fixed import FLOOR, fit_one
from experiments.revision.inference_study.selection import restricted_components
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index


def backward(beta, covariance, costs):
    """Greedy deletion in the profiled quadratic about the full likelihood fit."""
    b = np.asarray(beta, float).copy()
    v = np.asarray(covariance, float).copy()
    costs = np.asarray(costs, float)
    if b.ndim != 1 or v.shape != (b.size, b.size) or costs.shape != b.shape:
        raise ValueError("Incompatible slope blocks")
    if (not all(np.isfinite(a).all() for a in (b, v, costs)) or np.any(costs <= 0)
            or not np.allclose(v, v.T)):
        raise ValueError("Invalid slopes, covariance or costs")
    np.linalg.cholesky(v)
    active = np.ones(b.size, bool)
    while active.any():
        ids = np.flatnonzero(active)
        change = b[ids]**2 / v.diagonal()[ids] - costs[ids]
        i = np.argmin(change)
        if change[i] > 0:
            break
        j = ids[i]
        # Condition the current quadratic on beta_j = 0, not just its jth entry.
        col = v[:, j].copy()
        b -= col * (b[j]/col[j])
        v -= np.outer(col, col) / col[j]
        active[j] = False
    return active


def prices(n, pi, slopes):
    """Per-slope costs; constants shared by all supports can be omitted."""
    pi = np.asarray(pi, float)
    if n <= 1 or np.any(pi <= 0) or not np.isclose(pi.sum(), 1):
        raise ValueError("Invalid sample size or mixing proportions")
    return {"bic": np.full(len(pi)*slopes, np.log(n)),
            "local": np.repeat(np.log(np.maximum(2., n*pi)), slopes)}


def choose(candidates, costs):
    """Rank actual refitted log likelihoods, not quadratic approximations."""
    def criterion(item):
        key, ll = item
        mask = np.array(list(key)) == "1"
        if not np.isfinite(ll) or set(key) - {"0", "1"} or len(mask) != len(costs):
            raise ValueError("Invalid support or likelihood")
        return -2*ll + costs @ mask, int(mask.sum()), key
    return min(candidates.items(), key=criterion)[0]


def refit(x, y, comps, full, key, seed):
    mask = (np.array(list(key)) == "1").reshape(len(comps), x.shape[1]-1)
    mask = np.column_stack((np.ones(len(comps), bool), mask))
    state = dict(full, betas=list(np.where(mask, full["betas"], 0.)))
    _, baseline = compute_responsibilities(y=y, X=x, components=comps, **state)
    try:
        fit = fit_one(x, y, restricted_components(comps, mask), seed, 0, warm=state)
    except (RuntimeError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None
    if not fit.converged or not np.isfinite(fit.loglik) or fit.loglik < baseline - 1e-6:
        return None
    return float(fit.loglik)


def augment(x, y, comps, full, candidates, seed):
    """Add supports proposed under two costs; never remove a retained likelihood."""
    costs = prices(len(y), full["pi"], x.shape[1]-1)
    initial = {k: choose(candidates, c) for k, c in costs.items()}
    pool = dict(candidates)
    full_key = "1" * len(costs["bic"])
    info = vectorized_louis(X=x, y=y, components=comps, min_pi=FLOOR, **full)
    if abs(info.loglik - candidates[full_key]) > 1e-6:
        raise ValueError("Full likelihood does not match stored sample")
    result = dict(initial=initial, issues=list(info.issues) + list(info.restrictions),
                  proposals={}, refits={}, failed=[])
    if not result["issues"] and info.cov is not None:
        idx = _build_index(comps, x.shape[1])
        slopes = np.concatenate([np.arange(b.start+1, b.stop) for b in idx.beta_slices])
        beta, cov = info.theta_hat[slopes], info.cov[np.ix_(slopes, slopes)]
        for rule, price in costs.items():
            active = backward(beta, cov, price)
            key = "".join(map(str, active.astype(int)))
            result["proposals"][rule] = key
            if key == full_key or key in result["refits"] or key in result["failed"]:
                continue
            ll = refit(x, y, comps, full, key, seed)
            if ll is None:
                result["failed"].append(key)
                continue
            result["refits"][key] = ll
            pool[key] = max(ll, pool.get(key, -np.inf))
    result["selected"] = {k: choose(pool, c) for k, c in costs.items()}
    result["gain"] = {}
    for k, c in costs.items():
        old, new = initial[k], result["selected"][k]
        delta = np.array(list(old), int) - np.array(list(new), int)
        result["gain"][k] = float(2*(pool[new]-candidates[old]) + c @ delta)
    return result
