"""Evaluate the frozen models on identical observations; no tuning here."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import poisson, nbinom

from experiments.revision.applications import frozen_applications as f, continuous_report as cr
from experiments.revision.applications.common import plain, encoded, sha256, write_once


def record(output, value):
    write_once(output, encoded(json.loads(json.dumps(value, default=plain, allow_nan=False))))


def restore(fit, names, scaler):
    rows = sorted(fit["components"], key=lambda a: a["slot"])
    comps = f.c.components([r["family"] for r in rows])
    betas = [scaler.beta_to_fit_scale([r["coefficients"][v] for v in names]) for r in rows]
    return comps, dict(pi=np.array([r["weight"] for r in rows]), betas=betas,
                       extras=[r["extras"] for r in rows])


def count(x, y, names, fit):
    means, terms = np.zeros(len(y)), []
    for c in fit["components"]:
        mu = np.exp(x @ [c["coefficients"][v] for v in names])
        if c["family"] == "poisson":
            ll = poisson.logpmf(y, mu)
        elif c["family"] == "nb2":
            # Use a recurrence instead of cancellation in Gamma differences for tiny alpha.
            alpha = np.exp(c["extras"]["log_alpha"])
            r = 1/alpha
            if r < 1e5:
                ll = nbinom.logpmf(y, r, r/(r+mu))
            else:
                j = np.arange(1, int(max(y))+1)
                steps = np.log1p(alpha*(j-1))-np.log(j)
                ll = (y*np.log(mu)-(y+r)*np.log1p(alpha*mu)
                      + np.r_[0., steps.cumsum()][y.astype(int)])
        else:
            raise ValueError(c["family"])
        terms.append(ll+np.log(c["weight"]))
        means += mu*c["weight"]
    return logsumexp(terms, axis=0), (means-y)**2, None


def score(name, x, y, groups, names, scaler, fit):
    raw = x*scaler.scale_+scaler.mean_
    if name == "nhanes":
        ll, sq, rounded = cr.predict(raw, y, names, fit, True)
    else:
        ll, sq, rounded = count(raw, y, names, fit)
    comps, state = restore(fit, names, scaler)
    check = f.c.app.evaluate((x, y, groups), comps, state)
    np.testing.assert_allclose([ll.mean(), np.sqrt(sq.mean())], [check["log_score"], check["rmse"]],
                               rtol=0., atol=1e-7)
    if not np.isfinite(ll).all() or not np.isfinite(sq).all():
        raise ValueError("Non-finite predictions")
    if rounded is not None and not np.isfinite(rounded).all():
        raise ValueError("Invalid interval scores")
    return ll, sq, rounded


def aggregate(name, scores, model, units, fold, issues):
    table = {}
    for pair, fit in model.items():
        row = dict(issues=issues[pair])
        if fit is not None:
            row.update(bic=fit["bic"], df=fit["df"], weights=[c["weight"] for c in fit["components"]],
                       active=[c["active"] for c in fit["components"]])
        if pair in scores:
            ll, sq, mass = scores[pair]
            if len(ll) != len(units):
                raise ValueError("Incomplete evaluation")
            row.update(log_score=ll.mean(), rmse=np.sqrt(sq.mean()), n=len(ll))
            if mass is not None:
                row["interval_score"] = mass.mean()
        table["+".join(pair)] = row
    a, b = f.PAIRS[name], f.COMPARATORS[name]
    if a not in scores or b not in scores:
        return dict(models=table, issue="Primary comparison incomplete")
    delta = scores[a][0]-scores[b][0]
    _, idx = np.unique(units, return_inverse=True)
    by_unit = np.bincount(idx, weights=delta-delta.mean())
    spread = np.linalg.norm(by_unit)*np.sqrt(len(by_unit)/(len(by_unit)-1))/len(delta)
    parts = fold if name == "rand" else units
    detail = [dict(n=int(sum(parts==i)), delta=delta[parts==i].mean()) for i in np.unique(parts)]
    result = dict(models=table, delta_log_score=delta.mean(), paired_parts=detail,
                  units=len(by_unit), unit_spread=spread)
    if name == "nhanes":
        result["delta_interval_score"] = (scores[a][2]-scores[b][2]).mean()
    return result


def survey(root, cfg, rule):
    x, y, groups, scaler, names, fold = f.survey(root)
    if sha256(encoded(fold.tolist())) != cfg["splits"]["nhanes"] or names != cfg["columns"]["nhanes"]:
        raise ValueError("NHANES split or predictors changed")
    scores, models, issues = {}, {}, {}
    for label, path in cfg["nhanes_fits"].items():
        pair = tuple(label.split("+"))
        fit = json.loads(Path(path).read_bytes())["result"][rule]
        if tuple(r["family"] for r in fit["components"]) != pair:
            raise ValueError("Incorrect survey model")
        models[pair] = fit
        issues[pair] = fit["issues"]
        scores[pair] = score("nhanes", x, y, groups, names, scaler, fit)
    return aggregate("nhanes", scores, models, groups, None, issues)


def rand(root, cfg, rule):
    fits = {(t["fold"], tuple(t["families"])): r
            for t, r in f.report.records(root/f.VERSION/"rand")}
    models, issues, scores = {}, {}, {}
    design = [f.rand_data(root, i) for i in range(5)]
    fold = design[0][-1]
    if sha256(encoded(fold.tolist())) != cfg["splits"]["rand"]:
        raise ValueError("RAND split changed")
    units = np.empty(len(fold), dtype=int)
    for i, d in enumerate(design):
        units[fold == i] = d[2][2]
    for pair in f.library(f.PAIRS["rand"]):
        ll, sq = np.full(len(fold), np.nan), np.full(len(fold), np.nan)
        models[pair] = fits[5,pair].get(rule)
        issues[pair] = {}
        for i in range(6):
            row = fits[i,pair]
            if rule not in row:
                issues[pair][i] = row["issue"]
                continue
            fit = row[rule]
            if fit["issues"]:
                issues[pair][i] = fit["issues"]
            if i == 5:
                continue
            _, _, held, scaler, names, _, _ = design[i]
            ll[fold == i], sq[fold == i], _ = score("rand", *held, names, scaler, fit)
            np.testing.assert_allclose(ll[fold == i].mean(), fit["scores"]["log_score"], atol=1e-7)
        if np.isfinite(ll).all():
            scores[pair] = ll, sq, None
    return aggregate("rand", scores, models, units, fold, issues)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("name", choices=f.PAIRS)
    args = p.parse_args()
    cfg = f.check(args.folder)
    base = args.folder/f.VERSION
    function = survey if args.name == "nhanes" else rand
    result = {rule: function(args.folder, cfg, rule) for rule in ("ebic", "full")}
    record(base/(args.name+"_validation.json"), dict(result, freeze=sha256((base/"freeze.json").read_bytes()),
                                                     source=sha256(Path(__file__).read_bytes())))
