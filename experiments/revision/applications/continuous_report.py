"""Independent predictive scores and support summaries for NHANES."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import fisk, gamma, invweibull, lognorm


def predict(x, y, cols, fit, rounded):
    pred = np.zeros_like(y)
    terms, mass = [], np.zeros_like(y)
    for c in fit["components"]:
        e = c["extras"]
        eta = x @ np.array([c["coefficients"][v] for v in cols])
        if c["family"] == "gamma":
            shape = np.exp(e["log_shape"])
            law = gamma(shape, scale=np.exp(eta)/shape)
        elif c["family"] == "lognormal":
            law = lognorm(np.exp(e["log_sigma"]), scale=np.exp(eta))
        elif c["family"] in ("inverse_weibull", "loglogistic"):
            distribution = invweibull if c["family"] == "inverse_weibull" else fisk
            law = distribution(np.exp(-e["log_sigma"]), scale=np.exp(eta))
        else:
            raise ValueError(c["family"])
        pred += c["weight"]*law.mean()
        terms.append(np.log(c["weight"])+law.logpdf(y))
        if rounded:
            mass += c["weight"]*np.where(y < law.mean(), law.cdf(y+.05)-law.cdf(y-.05),
                                         law.sf(y-.05)-law.sf(y+.05))
    return logsumexp(terms, axis=0), (pred-y)**2, np.log(mass) if rounded else None


def groups(model):
    return [{v.split("=")[0] for v in c["active"]} for c in model["components"]]


def support(models):
    all_groups = [groups(m) for m in models]
    left, right = all_groups[-1]
    result = dict(shared=sorted(left & right), first_only=sorted(left-right),
                  second_only=sorted(right-left), repeated_exclusive=[], repeated_with_sign=[])
    for k in (0, 1):
        stable = set.intersection(*(g[k]-g[1-k] for g in all_groups))
        result["repeated_exclusive"].append(sorted(stable))
        signed = {}
        for v in sorted(stable):
            # For a factor require exactly the same nonzero contrasts and signs.
            signs = [{a: int(np.sign(c["coefficients"][a])) for a in c["active"]
                      if a.split("=")[0] == v} for c in [m["components"][k] for m in models]]
            if all(s == signs[0] for s in signs):
                signed[v] = signs[0]
        result["repeated_with_sign"].append(signed)
    return result
