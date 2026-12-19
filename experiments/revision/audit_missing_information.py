"""Retrospective ablation on all three count cells (no new estimation).

Use the previously specified null d1+d2=0, budget 50, same eligible fits,
same unpenalised estimates. Compare the observed-information variance with
inverting the expected complete-data curvature, i.e. freezing memberships.
This intentionally incomplete comparator is not an external package.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, gammaln
from scipy.stats import chi2

from experiments.revision.audit_joint_wald import SIZES, _prefetch
from mixglm.families._count_numerics import nb2_loglink_derivatives


def compare(task, files, reference):
    source, raw, saved = files
    meta = json.loads(source)
    if (task != meta["spec"] or hashlib.sha256(raw).hexdigest() != meta["npz_sha256"]
            or task["id"] != reference["id"]):
        raise ValueError("Task or data mismatch")
    fit = json.loads(saved)
    if fit["family_order"] != ["nb2", "poisson"] or not fit["valid_information"]:
        raise ValueError("Unexpected count fit")
    with np.load(io.BytesIO(raw)) as data:
        x, y = data["X_train"], data["y_train"]
    t = np.array([r["estimate"] for r in fit["rows"]])
    a = np.asarray(fit["jacobian"])
    x = x @ a[1:6, 1:6]
    b = np.linalg.solve(a, t)
    mu, rate, alpha = np.exp(x @ b[1:6]), np.exp(x @ b[7:]), np.exp(b[6])
    r = 1/alpha
    # Common factorial terms cancel from the posterior odds.
    nb = gammaln(y+r)-gammaln(r) + y*np.log(alpha*mu) - (y+r)*np.log1p(alpha*mu)
    w = expit(b[0]+nb-y*np.log(rate)+rate)
    g, h, u, v, cross = nb2_loglink_derivatives(y, mu, alpha)
    pi = expit(b[0])
    complete = np.zeros((12, 12))
    complete[0, 0] = len(y)*pi*(1-pi)
    complete[1:6, 1:6] = x.T @ ((-w*h)[:, None]*x)
    complete[1:6, 6] = complete[6, 1:6] = x.T @ (-w*cross)
    complete[6, 6] = -w @ v
    complete[7:, 7:] = x.T @ (((1-w)*rate)[:, None]*x)
    diff = np.column_stack((np.ones(len(y)), g[:, None]*x, u, (rate-y)[:, None]*x))
    missing = diff.T @ ((w*(1-w))[:, None]*diff)
    observed = np.asarray(fit["information_fit_coordinates"])
    np.testing.assert_allclose(complete-missing, observed, atol=1e-8, rtol=1e-8)
    c = np.zeros(12)
    c[[2, 3, 8, 9]] = [-1., -1., 1., 1.]
    estimate = c @ t
    def test(info):
        se = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(info), c @ a))
        return dict(se=se, p=chi2.sf((estimate/se)**2, 1))
    full, fixed = test(observed), test(complete)
    np.testing.assert_allclose(full["p"], reference["tests"]["summed"]["p"], atol=1e-9)
    if full["se"] < fixed["se"]-1e-10:
        raise ValueError("Unexpected variance ordering")
    return dict(id=task["id"], observed=full, frozen=fixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("wald", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path("reproducibility/20261117/records/production/manifest.json").read_text())
    tasks = {t["id"]: t for t in manifest["tasks"]["production"]}
    results = {}
    for n in SIZES:
        refs = json.loads((args.wald / f"poisson_nb2-{n}.json").read_text())["rows"]
        keys = [f"coverage-poisson_nb2-n{n}-r{i:04d}" for i in range(500)]
        if [r["id"] for r in refs] != keys:
            raise ValueError("Incomplete count records")
        records = _prefetch(args.archive, [tasks[key] for key in keys], 8)
        rows = [compare(t, f.result(), ref) for (t, f), ref in zip(records, refs)]
        stats = {m: int(sum(r[m]["p"] < .05 for r in rows)) for m in ("observed", "frozen")}
        stats["se_ratio"] = np.median([r["frozen"]["se"]/r["observed"]["se"] for r in rows])
        print(n, stats, flush=True)
        results[n] = dict(summary=stats, rows=rows)
    args.output.write_text(json.dumps(results, allow_nan=False) + "\n")
