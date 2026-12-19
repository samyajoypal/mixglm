"""Audit scores and report all continuous candidates without accessing test predictions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import fisk, gamma, invweibull, lognorm, norm, t

from experiments.revision.local_pilots import continuous, continuous_data as data, report
from experiments.revision.prepare_revision_inputs import encoded, write_once


def predict(x, y, cols, fit, rounded):
    pred = np.zeros_like(y)
    terms, mass = [], np.zeros_like(y)
    for c in fit["components"]:
        e = c["extras"]
        eta = x @ np.array([c["coefficients"][v] for v in cols])
        if c["family"] == "gaussian":
            law = norm(loc=eta, scale=np.exp(.5*e["log_sigma2"]))
        elif c["family"] == "student_t":
            law = t(2+np.exp(e["log_nu_m2"]), loc=eta, scale=np.exp(e["log_sigma"]))
        elif c["family"] == "gamma":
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


def audit(root, job, record, rule, errors):
    name, fold = job["name"], job["fold"]
    x, y, held, scaler, meta = data.prepare(root, name, fold)
    if meta != record["data"]:
        raise ValueError("Inconsistent inputs")
    model = record[rule]
    df = len(model["components"])-1
    for c in model["components"]:
        df += 1+len(c["active"])+len(c["extras"])
        if any(c["coefficients"][v] != 0 for v in set(meta["columns"][1:])-set(c["active"])):
            raise ValueError("Nonzero masked coefficient")
    if df != model["df"]:
        raise ValueError("Incorrect degrees of freedom")

    def raw(x):
        return x*scaler.scale_+scaler.mean_

    ll = predict(raw(x), y, meta["columns"], model, False)[0].sum()
    diff = abs(ll-model["ll"])
    errors["likelihood"].append(float(diff))
    np.testing.assert_allclose(-2*ll+df*np.log(len(y)), model["bic"], rtol=0., atol=1e-5)
    if held is None:
        return None
    xt, yt, groups = held
    ll, sq, mass = predict(raw(xt), yt, meta["columns"], model, name == "nhanes")
    for score, value in (("log_score", ll.mean()), ("rmse", np.sqrt(sq.mean()))):
        errors[score].append(float(abs(value-model["scores"][score])))
        np.testing.assert_allclose(value, model["scores"][score], rtol=1e-9, atol=1e-8)
    return ll, sq, mass, groups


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


def compare(pair, other):
    diffs = [a[0]-b[0] for a, b in zip(pair, other)]
    ids = np.concatenate([a[3] for a in pair])
    d = np.concatenate(diffs)
    units, idx = np.unique(ids, return_inverse=True)
    by_unit = np.bincount(idx, weights=d-d.mean())
    # Descriptive sampling-unit spread only: training sets overlap across folds.
    scale = np.linalg.norm(by_unit)*np.sqrt(len(units)/(len(units)-1))/len(d)
    ans = dict(delta_log_score=float(d.mean()), fold_deltas=[float(v.mean()) for v in diffs],
               unit_spread=float(scale), units=len(units))
    if pair[0][2] is not None:
        ans["delta_log_interval_probability"] = float(np.concatenate(
            [a[2]-b[2] for a, b in zip(pair, other)]).mean())
    return ans


def summarise(rows, name, rule, expanded=False):
    table, scores = {}, {}
    mixed = "+".join(data.PAIRS[name])
    for key in sorted({k for n, k, f in rows if n == name}):
        fits = [rows[name, key, i] for i in range(4)]
        models = [r[0].get(rule) for r in fits]
        dev = models[3]
        entry = table[key] = dict(issues={i: m["issues"] if m else r[0]["issue"]
                                         for i, (m, r) in enumerate(zip(models, fits))
                                         if not m or m["issues"]},
                                  converged_starts=[sum(s is not None for s in r[0]["starts"])
                                                    for r in fits])
        if dev:
            entry.update(bic=dev["bic"], df=dev["df"], active=[len(a) for a in groups(dev)],
                         weights=[c["weight"] for c in dev["components"]])
        if all(models):
            valid = scores[key] = [r[1][rule] for r in fits[:3]]
            if sum(len(r[0]) for r in valid) != fits[3][0]["data"]["train_rows"]:
                raise ValueError("Incomplete validation")
            entry.update(log_score=float(np.concatenate([v[0] for v in valid]).mean()),
                         rmse=float(np.sqrt(np.concatenate([v[1] for v in valid]).mean())))
            if len(set(key.split("+"))) > 1 and rule != "full":
                entry["support"] = support(models)
                entry["fold_active"] = [[len(a) for a in groups(m)] for m in models[:3]]
    if expanded:
        mixed = min((key for key in scores if len(set(key.split("+"))) > 1),
                    key=lambda key: table[key]["bic"])
    if mixed in scores:
        for key in scores.keys()-{mixed}:
            table[key]["mixed_minus_this"] = compare(scores[mixed], scores[key])
    return table


def summarise_all(rows, names, expanded=False):
    return {n: {rule: summarise(rows, n, rule, expanded) for rule in ("ebic", "bic", "full")} for n in names}


def generate(root):
    errors = {k: [] for k in ("likelihood", "log_score", "rmse")}
    primary, sensitivity, more, more_starts = {}, {}, {}, {}
    label = continuous.SCREEN
    for folder, target in ((label, primary), (label+"_starts", sensitivity),
                           (label+"_expanded", more), (label+"_expanded_starts", more_starts)):
        for job, result in report.records(root/folder):
            key = (job["name"], "+".join(job["families"]), job["fold"])
            checked = {r: audit(root, job, result, r, errors)
                       for r in ("full", "ebic", "bic") if r in result}
            if target is sensitivity or target is more_starts:
                short = primary if target is sensitivity else more
                if result["starts"][:8] != short[key][0]["starts"]:
                    raise ValueError("Start budgets are not nested")
            target[key] = (result, checked)
    if len(primary | more) != 136 or len(sensitivity | more_starts) != 43:
        raise ValueError("Incomplete pilot")
    return dict(data={name: data.prepare(root, name, 3)[-1] for name in data.FILES},
                audit={k: dict(n=len(v), maximum_absolute_error=max(v)) for k, v in errors.items()},
                primary=summarise_all(primary, data.FILES),
                sensitivity=summarise_all(primary | sensitivity, ("college", "nhanes")),
                expanded=summarise_all(primary | more, ("nhanes",), True),
                expanded_starts=summarise_all(primary | more | sensitivity | more_starts,
                                             ("nhanes",), True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write_once(args.output, encoded(generate(args.folder)))
