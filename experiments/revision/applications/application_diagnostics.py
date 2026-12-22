"""Post-fit numerical diagnostics only. Do not select or replace a solution."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import fisk, invweibull, nbinom, poisson

from experiments.revision.applications import application_inference as inference
from experiments.revision.applications import frozen_applications as f, application_validation as v


def log_terms(name, theta, idx, x, y):
    first, second = [x @ theta[b] for b in idx.beta_slices]
    if name == "nhanes":
        p, q = [float(np.exp(-theta[e.start])) for e in idx.extra_slices]
        a = fisk.logpdf(y, p, scale=np.exp(first))
        b = invweibull.logpdf(y, q, scale=np.exp(second))
    else:
        r = np.exp(-theta[idx.extra_slices[1].start])
        a = poisson.logpmf(y, np.exp(first))
        b = nbinom.logpmf(y, r, r/(r+np.exp(second)))
    return np.logaddexp(np.log(expit(theta[0]))+a, np.log(expit(-theta[0]))+b)


def verify(name, x, y, comps, state):
    idx = f.c.profile._build_index(comps, x.shape[1])
    result = inference.vectorized_louis(X=x, y=y, components=comps, **state)
    if result.issues or result.restrictions:
        raise ValueError("Check solution before numerical verification")
    scores = inference.row_scores(x, y, comps, state, idx)
    theta = result.theta_hat
    base = log_terms(name, theta, idx, x, y)
    np.testing.assert_allclose(base.sum(), result.loglik, rtol=0., atol=1e-7)
    # Whiten directions so all expected directional curvatures equal one.
    basis = np.linalg.cholesky(result.cov)
    directions = np.column_stack((basis, basis @ np.roll(np.eye(len(theta)), 1, axis=0)+basis))
    directions /= np.sqrt(np.diag(directions.T @ result.info @ directions))
    gradient, hessian = [], []
    h = .01
    for d in directions.T:
        plus, minus = [log_terms(name, theta+step*d, idx, x, y) for step in (h, -h)]
        gradient.append(np.linalg.norm((plus-minus)/(2*h)-scores @ d))
        hessian.append(abs((plus+minus-2*base).sum()/(h*h)+1))
    return dict(n_directions=len(gradient), likelihood_error=abs(base.sum()-result.loglik),
                max_directional_score_error=max(gradient), max_relative_curvature_error=max(hessian))


def diagnose(root, name):
    cfg = f.check(root)
    base = root/f.VERSION
    file = base/(name+"_inference.json")
    saved = json.loads(file.read_bytes())
    if saved["issues"]:
        return dict(issues=saved["issues"])
    if name == "nhanes":
        x, y, groups, scaler, names, _ = f.survey(root)
    else:
        x, y, _, scaler, names, groups, _ = f.rand_data(root, 5)
    comps = f.c.components(f.PAIRS[name])
    beta = [scaler.beta_to_fit_scale([co[n]["estimate"] for n in names]) for co in saved["coefficients"]]
    state = dict(pi=np.asarray(saved["weights"]), betas=beta, extras=saved["nuisance"])
    out = verify(name, x, y, comps, state)
    out["inference"] = f.sha256(file.read_bytes())
    out["source"] = f.sha256(Path(__file__).read_bytes())
    out["other_close_solutions"] = []
    distinct = [saved["ll"]]
    for j, ll in enumerate(saved["starts"]):
        if ll is None or saved["ll"]-ll > 2 or min(abs(ll-m) for m in distinct) < 1e-4:
            continue
        fit = f.c.app.fixed.fit_one(x, y, comps, cfg["inference_seeds"][name], j)
        if not fit.converged or abs(fit.loglik-ll) > 1e-5:
            raise ValueError("Replayed start changed")
        other = inference.inference(name, x, y, groups, scaler, names, f.c.app.pair.state(fit), ll)
        distinct.append(ll)
        out["other_close_solutions"].append({k: other[k] for k in
            ("ll", "weights", "issues", "contrasts", "joint") if k in other})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    out = {n: diagnose(args.folder, n) for n in f.PAIRS}
    v.record(args.folder/f.VERSION/"diagnostics.json", out)
