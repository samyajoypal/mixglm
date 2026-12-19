"""Exploratory joint tests on the frozen Gaussian/t samples; no new unrestricted fits."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.revision.inference_study.diagnose_joint import (
    CRITICAL, NULL, check_manifest, checkpoints, proportion, rank_p, squared_distance,
)
from experiments.revision.inference_study.fixed import FLOOR, generate
from mixglm.em.observed_polish import ObservedObjective
from mixglm.inference import vectorized_louis


# In the original regression coordinates, NORMAL spans the two restrictions.
# The remaining 12 orthonormal columns include the two slope midpoints.
C = np.eye(14)[2:4] - np.eye(14)[8:10]
NORMAL = C.T / np.sqrt(2.)
TANGENT = np.delete(np.eye(14), [8, 9], axis=1)
TANGENT[8:10, 2:4] = np.eye(2)
TANGENT[:, 2:4] /= np.sqrt(2.)
ANCHOR = C.T @ NULL / 2
FREE = [i for i in range(14) if i not in (8, 9)]
METHODS = ("wald", "lr", "score")


def adequate(info):
    ev = np.linalg.eigvalsh(info)
    return ev[0] > 0 and ev[-1] <= 1e12 * ev[0]


def efficient_statistic(u, info):
    """Eliminate nuisance score and curvature in the same tangent basis."""
    i_nn = TANGENT.T @ info @ TANGENT
    cross = NORMAL.T @ info @ TANGENT
    adjust = np.linalg.solve(i_nn, cross.T).T
    efficient = NORMAL.T @ u - adjust @ (TANGENT.T @ u)
    schur = NORMAL.T @ info @ NORMAL - adjust @ cross.T
    return float(efficient @ np.linalg.solve(schur, efficient))


def exchange(t):
    other = t.copy()
    other[0] = -t[0]
    other[1:6], other[7:12] = t[7:12], t[1:6]
    return other


def profile(obj):
    def value(z):
        f, g = obj.value_gradient(ANCHOR + TANGENT @ z)
        return f, TANGENT.T @ g

    candidates = []
    for initial in (obj.x0, exchange(obj.x0)):
        z = TANGENT.T @ initial
        ans = minimize(value, z, method="L-BFGS-B", jac=True,
                       bounds=[obj.bounds[i] for i in FREE],
                       options=dict(gtol=1e-9, ftol=1e-14, maxiter=1000, maxls=50))
        if np.isfinite(ans.fun):
            candidates.append((ans.fun, ANCHOR + TANGENT @ ans.x))
    return min(candidates, key=lambda a: a[0], default=(np.inf, None))


def evaluate(pair):
    task, result = pair
    n, h = task["n"], task["h"]
    std, y, comps, scaler, truth = generate("gaussian_t", n, h, task["seed"])
    if result["truth"] != truth:
        raise ValueError("Generator changed")
    x = std * scaler.scale_ + scaler.mean_
    r = result["primary"]
    t = np.array(r["theta"])
    extras = [dict(log_sigma2=t[6]), dict(log_sigma=t[12], log_nu_m2=t[13])]
    obj = ObservedObjective(y, x, comps, r["pi"], [t[1:6], t[7:12]], extras, np.zeros(n), 0.)
    if (not np.allclose(t, obj.x0, atol=1e-10, rtol=0.)
            or abs(n * obj.value_gradient(t)[0] + r["loglik"]) > 1e-6):
        raise ValueError("Archived unrestricted likelihood mismatch")
    row = dict(id=task["id"], n=n, h=h, reversed=r["reversed_distance"])
    if "joint_truth" in r:
        row["wald"] = squared_distance(C @ t, C @ r["cov"] @ C.T, NULL)
    f, theta = profile(obj)
    if theta is None:
        return dict(row, problem="no finite fit")
    pi, beta, extras, _ = obj.unpack(theta)
    if min(pi) < FLOOR:
        return dict(row, problem="weight below minimum")
    fit = vectorized_louis(y=y, X=x, components=comps, pi=pi, betas=beta, extras=extras,
                           min_pi=FLOOR, information_only=True)
    if (np.max(abs(C @ fit.theta_hat - NULL)) > 1e-9 or abs(fit.loglik+n*f) > 1e-6):
        raise ValueError("Restricted parametrisation mismatch")
    row["gap"] = r["loglik"] - fit.loglik
    row["theta"] = theta.tolist()
    issues = [i for i in fit.issues if i != "not stationary"]
    if issues:
        return dict(row, problem="; ".join(issues))
    u = TANGENT.T @ fit.score
    info = TANGENT.T @ fit.info @ TANGENT
    if not adequate(info):
        return dict(row, problem="tangent curvature")
    if (np.max(abs(u))/n > 1e-6 or abs(fit.score[0])/(2*n*pi.prod()) > 1e-6
            or u @ np.linalg.solve(info, u) > 1e-4):
        return dict(row, problem="tangent score")
    if "wald" in row and row["gap"] >= -1e-6:
        row["lr"] = 2*max(0., row["gap"])
    if adequate(fit.info):
        row["score"] = efficient_statistic(fit.score, fit.info)
    else:
        row["problem"] = "joint curvature"
    return row


def compare(rows):
    result = {"total": len(rows)}
    for key in METHODS:
        valid = [r for r in rows if key in r]
        result[key] = proportion(sum(r[key] > CRITICAL for r in valid), len(valid))
    return result


def summarise(rows):
    common = [r for r in rows if all(k in r for k in METHODS)]
    differences = {}
    for k, l in combinations(METHODS, 2):
        diff = np.array([int(r[k] > CRITICAL) - int(r[l] > CRITICAL) for r in common])
        differences[k + "_minus_" + l] = dict(
            first_only=int((diff > 0).sum()), second_only=int((diff < 0).sum()),
            mean=float(diff.mean()) if len(diff) else None,
            mcse=float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff) > 1 else None)
    return dict(all=compare(rows), paired=compare(common),
                differences=differences,
                reversed=compare([r for r in common if r["reversed"]]),
                aligned=compare([r for r in common if not r["reversed"]]),
                issues=dict(Counter(r["problem"] for r in rows if "problem" in r)),
                higher=sum(r.get("gap", 0.) < -1e-6 for r in rows),
                higher_eligible=sum(r.get("gap", 0.) < -1e-6 and "wald" in r for r in rows))


def calibration(rows, null):
    def first_half(row):
        return int(row["id"].rsplit("-r", 1)[1]) < 500

    evaluation = [r for r in rows if r["h"] or not first_half(r)]
    common = [r for r in evaluation if all(k in r for k in METHODS)]
    results = {}
    for k in METHODS:
        ref = np.array([r[k] for r in null if first_half(r) and k in r])
        if not len(ref):
            raise ValueError("Missing calibration sample")
        entry = dict(reference=len(ref), q95=float(np.quantile(ref, .95)))
        for label, sample in (("all", evaluation), ("paired", common)):
            stats = [r[k] for r in sample if k in r]
            entry[label] = proportion(sum(rank_p(t, ref) <= .05 for t in stats), len(stats))
        results[k] = entry
    return results


def run(root, original, records, workers, reuse=False):
    archived, digest, runtime = check_manifest(root, original)
    groups = defaultdict(list)
    if not reuse:
        with records.open("x") as out, ProcessPoolExecutor(workers) as pool:
            stream = pool.map(evaluate, checkpoints(root, archived, digest), chunksize=8)
            for i, row in enumerate(stream, 1):
                print(json.dumps(row, allow_nan=False), file=out)
                if i % 1000 == 0:
                    print(i, "records", flush=True)
    with records.open() as inp:
        for task, line in zip(archived["tasks"], inp, strict=True):
            row = json.loads(line)
            if any(row[key] != task[key] for key in ("id", "n", "h")):
                raise ValueError("Profile record out of sequence")
            groups[row["n"], row["h"]].append(row)
    cells = {}
    for cell in original["cells"]:
        n, h = cell["n"], cell["h"]
        summary = summarise(groups[n, h])
        summary["calibration"] = calibration(groups[n, h], groups[n, 0])
        w = summary["all"]["wald"]
        if (summary["all"]["total"] != cell["planned"] or w["n"] != cell["eligible"]
                or (h == 0 and w["count"] != cell["tests"]["joint_truth"]["count"])):
            raise ValueError("Incomplete or inconsistent comparison")
        cells.setdefault(n, {})[h] = summary
    return dict(manifest=digest, runtime=runtime,
                records_sha256=hashlib.sha256(records.read_bytes()).hexdigest(), cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "original", "records", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse", action="store_true", help="Summarise the existing JSON lines")
    a = parser.parse_args()
    report = run(a.root, json.loads(a.original.read_bytes()), a.records, a.workers, a.reuse)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
