"""Audit local pilot records and export aggregate results. No refitting or participant data."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import beta, norm, poisson, t as student

from experiments.revision.local_pilots import applications, bounded, distinct
from experiments.revision.prepare_revision_inputs import encoded, sha256, write_once
from mixglm.utils.standardize import Standardizer


def records(folder):
    raw = (folder/"manifest.json").read_bytes()
    cfg = json.loads(raw)
    for name, digest in cfg["sources"].items():
        if sha256(Path(name).read_bytes()) != digest:
            raise ValueError(f"Changed pilot source: {name}")
    if len(list(folder.glob("*.json"))) != len(cfg["tasks"])+1:
        raise ValueError(f"Unexpected checkpoint count for {folder}")
    manifest = sha256(raw)
    for task in cfg["tasks"]:
        r = json.loads((folder/(task["id"]+".json")).read_bytes())
        if r["task"] != task or r["manifest"] != manifest:
            raise ValueError(task["id"])
        yield task, r["result"]


def likelihood(x, y, theta):
    p = x.shape[1]
    theta = np.array(theta)
    m = expit(x @ theta[1:1+p])
    phi = np.exp(theta[1+p])
    first = beta.logpdf(y, m*phi, (1-m)*phi)
    second = norm.logpdf(logit(y), x @ theta[-1-p:-1], np.exp(theta[-1]))-np.log(y*(1-y))
    return np.logaddexp(first-np.logaddexp(0., -theta[0]), second-np.logaddexp(0., theta[0])).sum()


def audit_fit(task, b, scalar, joint):
    x, y = bounded.draw(task["n"], task["seed"], b)
    errors = []
    if "theta" in scalar:
        errors.append(abs(likelihood(x, y, scalar["theta"])-scalar["loglik"]))
        if "null" in scalar:
            null = scalar["null"]
            z = Standardizer().fit(x).transform(x)
            errors.append(abs(likelihood(z, y, null["theta"])-null["ll"]))
    if "lr" in joint:
        for key in ("unrestricted", "restricted"):
            f = joint[key]
            errors.append(abs(likelihood(x, y, f["theta"])-f["ll"]))
        q = np.array(joint["restricted"]["theta"])
        np.testing.assert_allclose(q[2:4]-q[8:10], bounded.NULL, atol=1e-9, rtol=0.)
        if "draws" in joint:
            values = [d["lr"] for d in joint["draws"] if "lr" in d]
            if len(joint["draws"]) != task["draws"]:
                raise ValueError("Incomplete bootstrap")
            low = 1+sum(v >= joint["lr"] for v in values)
            high = low+task["draws"]-len(values)
            np.testing.assert_array_equal(joint["bounds"], np.array([low, high])/(task["draws"]+1))
    if not np.all(np.isfinite(errors)) or max(errors, default=0) > 1e-6:
        raise ValueError(f"Likelihood discrepancy for {task['id']}: {errors}")
    return errors


def contrast(root, wider):
    pilot = "distinct" if wider else "fixed"
    paired = {} if wider else {t["seed"]: (t, r) for t, r in records(root/"joint")}
    groups, errors = defaultdict(list), []
    for task, r in records(root/pilot):
        n, h = task["n"], task["h"]
        if wider:
            s, j = r["scalar"], r["joint"]
            b = distinct.coefficients(n, h)
        else:
            s = r
            task, j = paired.pop(task["seed"], (task, {}))
            b = bounded.fixed_beta(n, h)
        errors.extend(audit_fit(task, b, s, j))
        groups[n, h].append((s, j))
    if paired:
        raise ValueError("Unmatched diagnostic samples")
    cells = []
    for (n, h), group in sorted(groups.items()):
        s, j = zip(*group)
        eligible = [r for r in s if "delta" in r]
        valid = [r for r in j if "lr" in r]
        boots = [r for r in valid if "bounds" in r]
        est = np.array([r["delta"] for r in eligible])
        err = est-h/np.sqrt(n)
        cells.append(dict(n=n, h=h, planned=len(s), scalar_available=len(est),
                          scalar_lr_available=sum("lr" in r for r in s),
                          reversed=sum(r.get("reversed_distance", False) for r in s),
                          scalar_bias=float(err.mean()), scalar_rmse=float(np.sqrt(np.mean(err**2))),
                          coverage=sum(r["covered"] for r in eligible),
                          scalar_wald=sum(r["wald"] < .05 for r in eligible),
                          scalar_lr=sum(r.get("lr", 1) < .05 for r in s),
                          joint_wald=sum(r["joint_null"] < .05 for r in eligible),
                          joint_lr_available=len(valid), joint_lr=sum(r["chi_square"] < .05 for r in valid),
                          bootstrap_attempts=len(boots), bootstrap=sum(r["bounds"][1] <= .05 for r in boots),
                          unresolved=sum(r["bounds"][0] <= .05 < r["bounds"][1] for r in boots),
                          failed_draws=sum("error" in a for r in boots for a in r["draws"]),
                          joint_failures=Counter(r["error"] for r in j if "error" in r)))
    return dict(cells=cells, checked=len(errors), max_error=float(max(errors)))


def selection(root):
    groups = defaultdict(list)
    for task, r in records(root/"support"):
        groups[task["scenario"], task["n"]].append(r)
    cells = []
    for (sc, n), rows in sorted(groups.items()):
        stats = {}
        for arm in ("pool", "profile"):
            for rule in ("bic", "ebic"):
                pairs = [(r["truth"], r[arm]["decisions"][rule]) for r in rows if "decisions" in r[arm]]
                a, b = [np.array([list(x) for x in keys]) == "1" for keys in zip(*pairs)]
                tp = (a & b).sum(axis=1)
                fp = (~a & b).sum(axis=1)
                stats[arm+"_"+rule] = dict(available=len(a), exact=int((a == b).all(axis=1).sum()),
                    sensitivity=float(np.mean(tp/a.sum(axis=1))),
                    fdp=float(np.mean(fp/np.maximum(1, tp+fp))),
                    second_active=int(b[:, 19:].any(axis=1).sum()))
        ratios = [r["pool"]["wall"]/r["profile"]["wall"] for r in rows if
                  all("decisions" in r[k] for k in ("pool", "profile"))]
        cells.append(dict(scenario=sc, n=n, planned=len(rows), methods=stats,
                          paired=len(ratios), median_ratio=float(np.median(ratios))))
    return cells


def check_scores(fit, held, scaler, columns):
    if held is None:
        if fit["scores"] is not None:
            raise ValueError("Resubstitution reported as test")
        return []
    x, y, ids = held
    original = x*scaler.scale_+scaler.mean_
    pred, log_terms = np.zeros(len(x)), []
    for c in fit["components"]:
        loc = original @ [c["coefficients"][name] for name in columns]
        ex, family = c["extras"], c["family"]
        if family == "gaussian":
            ll = norm.logpdf(y, loc, np.exp(ex["log_sigma2"]/2))
        elif family == "student_t":
            ll = student.logpdf(y, 2+np.exp(ex["log_nu_m2"]), loc, np.exp(ex["log_sigma"]))
        elif family == "poisson":
            loc = np.exp(loc)
            ll = poisson.logpmf(y, loc)
        elif family == "nb2":
            # Use the probability recurrence for nearly Poisson fits.
            alpha = np.exp(ex["log_alpha"])
            z = np.log1p(alpha*np.exp(loc))
            steps = np.arange(1, int(y.max())+1)
            increments = np.log((1+alpha*(steps-1))/steps)
            ll = -z/alpha + y*(loc-z) + np.r_[0., increments.cumsum()][y.astype(int)]
            loc = np.exp(loc)
        else:
            raise ValueError(family)
        pred += c["weight"]*loc
        log_terms.append(ll+np.log(c["weight"]))
    logscore = logsumexp(log_terms, axis=0)
    mse = (y-pred)**2
    if len(np.unique(ids)) == len(y):
        grouped = [logscore.mean(), mse.mean()]
    else:
        grouped = np.mean([[logscore[ids == k].mean(), mse[ids == k].mean()] for k in np.unique(ids)], axis=0)
    values = dict(log_score=logscore.mean(), rmse=np.sqrt(mse.mean()),
                  participant_log_score=grouped[0], participant_rmse=np.sqrt(grouped[1]))
    errors = [abs(float(v)-fit["scores"][k]) for k, v in values.items()]
    if not np.isfinite(errors).all() or max(errors) > 1e-6:
        raise ValueError(f"Held-out prediction discrepancy: {errors}")
    return errors


def empirical(root):
    groups, errors = defaultdict(list), []
    last = None
    issues = {}
    for task, r in records(root/"applications"):
        if task["spec"] != last:
            last = task["spec"]
            _, _, held, scaler, data = applications.prepare(last)
        if r["data"] != data:
            raise ValueError("Input metadata changed")
        if "issue" in r:
            issues[task["id"]] = r["issue"]
        for rule in ("full", "bic", "ebic"):
            if rule not in r:
                continue
            fit = r[rule]
            errors.extend(check_scores(fit, held, scaler, data["columns"]))
            groups["+".join(task["families"])+":"+rule].append(fit)
    results = {}
    for key, fits in groups.items():
        held = [f for f in fits if f["scores"] is not None]
        full = next((f for f in fits if f["scores"] is None), None)
        results[key] = dict(available=len(held), full_data=full,
            scores={k:float(np.mean([f["scores"][k] for f in held])) for k in held[0]["scores"]} if held else {},
            frequencies=[Counter(name for f in held for name in f["components"][j]["active"])
                         for j in range(len(fits[0]["components"]))],
            held_t_df=[2+float(np.exp(c["extras"]["log_nu_m2"])) for f in held
                       for c in f["components"] if c["family"] == "student_t"],
            held_nb2_alpha=[float(np.exp(c["extras"]["log_alpha"])) for f in held
                            for c in f["components"] if c["family"] == "nb2"])
    return dict(issues=issues, models=results, checked=len(errors), max_error=max(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = dict(original=contrast(args.folder, False), distinct=contrast(args.folder, True),
                  support=selection(args.folder), applications=empirical(args.folder))
    write_once(args.output, encoded(result))
