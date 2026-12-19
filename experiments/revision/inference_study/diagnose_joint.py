"""Replay the saved Gaussian/t checkpoints without running the optimiser."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import poch
from scipy.stats import binomtest

from experiments.revision.inference_study.fixed import generate
from experiments.revision.inference_study.run import manifest
from mixglm.inference import vectorized_louis


NULL = np.array([1.45, -1.45])
ROTATE = np.array([[1., 1.], [1., -1.]])
CRITICAL = -2*np.log(.05)  # two degrees of freedom


def wald_parts(estimate, covariance, target):
    """Partition the quadratic form into a scalar and a residual component."""
    residual = ROTATE @ (estimate - target)
    v = ROTATE @ covariance @ ROTATE.T
    slope = v[1, 0]/v[0, 0]
    conditional = v[1, 1] - slope*v[0, 1]
    first = residual[0]**2 / v[0, 0]
    second = (residual[1]-slope*residual[0])**2 / conditional
    return first, second


def squared_distance(estimate, covariance, target):
    z = np.linalg.solve(np.linalg.cholesky(covariance), estimate-target)
    return float(z @ z)


def distances(estimate, covariance, target):
    """Named-family and unordered Wald distances; the hypotheses differ."""
    labelled = squared_distance(estimate, covariance, target)
    return labelled, min(labelled, squared_distance(estimate, covariance, -target))


def rank_p(stat, reference):
    return (1 + np.count_nonzero(reference >= stat))/(1 + len(reference))


def loglik(x, y, beta, pi, sigma_g, scale_t, nu):
    u, v = (y[:, None] - x @ beta.T).T
    normal = np.log(pi[0]/sigma_g)-.5*np.log(2*np.pi)-.5*(u/sigma_g)**2
    student = (np.log(pi[1]/scale_t) + np.log(poch(nu/2, .5)) - .5*np.log(nu*np.pi)
               - .5*(nu+1)*np.log1p((v/scale_t)**2/nu))
    return float(np.logaddexp(normal, student).sum())


def replay(task, result):
    n, h = task["n"], task["h"]
    std, y, comps, scaler, truth = generate("gaussian_t", n, h, task["seed"])
    if result["truth"] != truth:
        raise ValueError("Generator changed")
    x = std * scaler.scale_ + scaler.mean_
    true = np.array(truth["beta_input_scale"])
    target = (true[0]-true[1])[1:3]
    np.testing.assert_allclose(target, NULL+h/(2*np.sqrt(n)), atol=1e-13)
    base = loglik(x, y, true, truth["pi"], 1., 1., 4.)
    swapped = loglik(x, y, true[::-1], truth["pi"][::-1], 1., 1., 4.)
    r = result["primary"]
    t = np.asarray(r["theta"])
    beta = np.stack((t[1:6], t[7:12]))
    pi = np.asarray(r["pi"])
    nu = 2+np.exp(t[13])
    nuisance = (np.exp(t[6]/2), np.exp(t[12]), nu)
    fitted = loglik(x, y, beta, pi, *nuisance)
    other = loglik(x, y, beta[::-1], pi[::-1], *nuisance)
    rev = bool(np.linalg.norm(beta-true[::-1]) < np.linalg.norm(beta-true))
    error = abs(fitted-r["loglik"])
    if error > 1e-7 or rev != r["reversed_distance"] or abs(t[0]-np.log(pi[0]/pi[1])) > 1e-9:
        raise ValueError("Saved fit disagrees with reconstruction")
    row = dict(rep=task["replication"], ll_error=error, reversed=rev, df=nu,
               issues=r["issues"], eligible="joint_truth" in r, swapped_true=swapped>base,
               better_witness=max(base, swapped, other)>fitted+1e-6,
               better_swapped=other>fitted+1e-6, swapped_gain=other-fitted,
               truth_gap=base-fitted, alternate_truth_gap=swapped-fitted,
               upper=t[13] >= np.log(1e6)-1e-5, lower=t[13] <= np.log(1e-8)+1e-5)
    if not row["eligible"]:
        return row
    # The simple slope slices correspond to the saved, original-scale theta.
    c = np.eye(14)[2:4]-np.eye(14)[8:10]
    estimate = c @ t
    cov = np.asarray(r["cov"])
    v = c @ cov @ c.T
    if not np.all(np.isfinite(v)) or not np.allclose(v, v.T):
        raise ValueError("Invalid archived contrast covariance")
    observed = vectorized_louis(
        X=x, y=y, components=comps, pi=pi, betas=beta, information_only=True,
        extras=[dict(log_sigma2=t[6]), dict(log_sigma=t[12], log_nu_m2=t[13])])
    alt_v = c @ np.linalg.solve(observed.info, c.T)
    cov_error = np.max(abs(v-alt_v))/np.max(abs(v))
    single, residual = wald_parts(estimate, v, target)
    labelled, unordered = distances(estimate, v, target)
    fixed, fixed_unordered = distances(estimate, v, NULL)
    p_error = abs(np.exp(-labelled/2)-r["joint_truth"])
    if (p_error > 1e-9 or cov_error > 1e-6 or
            not np.isclose(single+residual, labelled, rtol=1e-9, atol=1e-9)
            or abs(estimate.sum()-r["delta"]) > 1e-9
            or abs(np.sqrt(v.sum())-r["se"]) > 1e-9):
        raise ValueError("Wald replay mismatch")
    row.update(labelled=labelled, unordered=unordered, fixed=fixed, fixed_unordered=fixed_unordered,
               single=single, residual=residual, scalar_reject=r["wald"] < .05,
               negative=estimate[0] < estimate[1], sign_gap=estimate[0]-estimate[1],
               condition=r["condition"], p_error=p_error, cov_error=cov_error)
    if task["audit"]:
        e = result["extended"]
        row["extended_available"] = "joint_truth" in e
        if row["extended_available"]:
            row["extended_changed"] = (e["joint_truth"] < .05) != (r["joint_truth"] < .05)
            row["orientation_changed"] = e["reversed_distance"] != rev
    return row


def proportion(count, n):
    ci = binomtest(count, n).proportion_ci(method="wilson") if n else None
    return dict(count=int(count), n=n, rate=count/n if n else None, wilson95=list(ci) if ci else None)


def describe(rows):
    eligible = [r for r in rows if r["eligible"]]
    rejected = [r for r in eligible if r["labelled"] > CRITICAL]

    def median(key):
        return float(np.median([r[key] for r in eligible])) if eligible else None

    return dict(planned=len(rows), eligible=len(eligible),
                joint=proportion(len(rejected), len(eligible)),
                unordered=proportion(sum(r["unordered"] > CRITICAL for r in eligible), len(eligible)),
                scalar=proportion(sum(r["scalar_reject"] for r in eligible), len(eligible)),
                negative=int(sum(r["negative"] for r in eligible)),
                lower=int(sum(r["lower"] for r in rows)), upper=int(sum(r["upper"] for r in rows)),
                witness=int(sum(r["better_witness"] for r in rows)),
                exchanged_truth_higher=int(sum(r["swapped_true"] for r in eligible)),
                median_df=median("df"), median_condition=median("condition"),
                median_sum_stat=median("single"), median_residual_stat=median("residual"),
                median_labelled=median("labelled"), median_sign_gap=median("sign_gap"))


def summarise(groups, original):
    summary = {}
    for cell in original["cells"]:
        n, h = cell["n"], cell["h"]
        rows = groups[n, h]
        reverse = [r for r in rows if r["reversed"]]
        regular = [r for r in rows if not r["reversed"]]
        total = describe(rows)
        if (len(rows) != cell["planned"] or len(reverse) != cell["reversed"]
                or total["eligible"] != cell["eligible"]
                or total["joint"]["count"] != cell["tests"]["joint_truth"]["count"]
                or total["scalar"]["count"] != cell["tests"]["wald"]["count"]):
            raise ValueError("Inconsistent original aggregate results")
        nsummary = summary.setdefault(n, {})
        reference = np.array([r["fixed"] for r in groups[n, 0] if r["eligible"] and r["rep"] < 500])
        evaluation = [r for r in rows if r["eligible"] and (h != 0 or r["rep"] >= 500)]
        if not len(reference):
            raise ValueError("No reference observations")
        test = dict(reference=len(reference), reference_q95=float(np.quantile(reference, .95)),
                    planned=500, eligible=len(evaluation))
        for key in ("fixed", "fixed_unordered"):
            test[key] = proportion(sum(r[key] > CRITICAL for r in evaluation), len(evaluation))
        test["oracle_rank"] = proportion(
            sum(rank_p(r["fixed"], reference) <= .05 for r in evaluation), len(evaluation))
        nsummary[h] = dict(all=total, reversed=describe(reverse), aligned=describe(regular),
                            validation=test, issues=dict(Counter(i for r in rows for i in r["issues"])))
    return summary


def check_manifest(root, original):
    raw = (root/"manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    archived = json.loads(raw)
    expected = manifest("focus", False)
    runtime = expected["runtime"]
    if any(archived["runtime"][k] != runtime[k] for k in ("numpy", "scipy")):
        raise ValueError("Use the original NumPy and SciPy versions")
    expected["runtime"] = archived["runtime"]
    if digest != original["digest"] or expected != archived:
        raise ValueError("Manifest or source mismatch")
    return archived, digest, runtime


def checkpoints(root, archived, digest):
    for i, task in enumerate(archived["tasks"]):
        path = root/f"part-{i%archived['shards']:03d}"/(task["id"]+".json")
        record = json.loads(path.read_bytes())
        if task != record["task"] or record["manifest"] != digest:
            raise ValueError(f"Incorrect task: {path}")
        yield task, record["result"]


def run(root, original):
    archived, digest, runtime = check_manifest(root, original)
    groups = defaultdict(list)
    for task, result in checkpoints(root, archived, digest):
        groups[task["n"], task["h"]].append(replay(task, result))
    rows = [r for group in groups.values() for r in group]
    valid = [r for r in rows if r["eligible"]]
    checked = [r for r in valid if r.get("extended_available")]
    return dict(manifest=digest, runtime=runtime, records=len(rows), eligible=len(valid),
                max_ll_error=max(r["ll_error"] for r in rows),
                max_cov_relative_error=max(r["cov_error"] for r in valid),
                max_joint_p_error=max(r["p_error"] for r in valid),
                witness=sum(r["better_witness"] for r in rows),
                largest_gain={k: max(r[k] for r in rows)
                              for k in ("truth_gap", "alternate_truth_gap", "swapped_gain")},
                audit_both=len(checked), audit_changed=sum(r["extended_changed"] for r in checked),
                audit_orientation_changed=sum(r["orientation_changed"] for r in checked),
                cells=summarise(groups, original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "original", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = run(args.root, json.loads(args.original.read_bytes()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print({k: v for k, v in report.items() if k != "cells"})
