"""Scenario D: independent bounded-response generation, calibration and fixed-model tests."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import chi2

from experiments.revision.inference_study import fixed
from experiments.revision.inference_study.balanced_design import POSITIONS, REFERENCE, TARGET
from experiments.revision.local_pilots.common import components, run, task
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index
from mixglm.sim.design import DesignConfig, make_design
from mixglm.utils.standardize import Standardizer

NAMES = ("beta", "logit_normal")
PI = np.array([.6, .4])
PHI, SIGMA = 25., .85
INTERCEPT = [-1., 1.15]
NULL = np.array([.4, -.4])


def fixed_beta(n, h):
    # Contrasts of logit(mean) and mean(logit), not two logit means.
    b = np.array([[-1., .16, -.16, .12, -.08], [1.15, -.24, .24, -.14, .10]])
    b[0, 1:3] += h/(4*np.sqrt(n))
    b[1, 1:3] -= h/(4*np.sqrt(n))
    return b


def responses(x, beta, pi, phi, sigma, rng):
    first = rng.random(len(x)) < pi[0]
    m = expit(x[first] @ beta[0])
    y = np.empty(len(x))
    y[first] = rng.beta(m*phi, (1-m)*phi)
    y[~first] = expit(x[~first] @ beta[1]+sigma*rng.standard_normal((~first).sum()))
    if not np.all((y > 1e-8) & (y < 1-1e-8)):
        raise ValueError("Observation outside analytical Beta domain; do not clip or resample")
    return y


def draw(n, seed, beta):
    rng = np.random.default_rng(seed)
    x = make_design(DesignConfig(n=n, p=beta.shape[1], rho=.2), rng)
    return x, responses(x, beta, PI, PHI, SIGMA, rng)


def population_se(beta, n, stream):
    x, y = draw(n, seed_for("bounded-design-v1", stream), beta)
    comps = components(NAMES)
    info = vectorized_louis(y=y, X=x, components=comps, pi=PI, betas=list(beta),
                            extras=[dict(log_phi=np.log(PHI)), dict(log_sigma=np.log(SIGMA))],
                            information_only=True, batch_size=4096).info
    np.linalg.cholesky(info)
    var = np.diag(np.linalg.inv(info/n))/REFERENCE
    idx = _build_index(comps, x.shape[1])
    return np.sqrt(np.stack([var[s][pos] for s, pos in zip(idx.beta_slices, POSITIONS)]))


def calibrate():
    beta = np.zeros((2, 20))
    beta[:, 0] = INTERCEPT
    slots = np.arange(2)[:, None], POSITIONS
    signs = np.array([[1, -1, 1, -1], [-1, 1, -1, 1]])
    beta[slots] = signs*.15
    for step in range(6):
        beta[slots] = signs*TARGET*population_se(beta, 100000, step)
    beta = beta.round(4)
    signal = abs(beta[slots])/population_se(beta, 400000, "validation")
    if np.max(abs(signal/TARGET-1)) > .05:
        raise ValueError(f"Signal calibration missed 5% tolerance: {signal}")
    return dict(names=NAMES, beta=beta.tolist(), phi=PHI, sigma=SIGMA, pi=PI.tolist(),
                target=TARGET.tolist(), signal=signal.tolist(), reference=REFERENCE)


def assess(t):
    n, h, seed = t["n"], t["h"], t["seed"]
    beta = fixed_beta(n, h)
    x, y = draw(n, seed, beta)
    scaler = Standardizer().fit(x)
    x = scaler.transform(x)
    comps = components(NAMES)
    fits = fixed.fit_starts(x, y, comps, seed, fixed.PRIMARY)
    r = fixed.assess(x, y, comps, scaler, dict(beta_input_scale=beta.tolist()), fits)
    if "cov" in r:
        # The existing joint_truth diagnostic tests the generating vector, not the fixed null.
        _, c = fixed.coordinates(comps, scaler)
        delta = c @ r["theta"] - NULL
        v = c @ r["cov"] @ c.T
        r["joint_null"] = float(chi2.sf(delta @ np.linalg.solve(v, delta), 2))
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=["design", "fixed"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reps", type=int, default=20, help="per signed alternative; twice this under the null")
    args = p.parse_args()
    if args.mode == "design":
        design = calibrate()
        write_once(args.folder/"design.json", encoded(design))
        print(design)
    else:
        tasks = [task("fixed", f"n{n}-h{h}-r{i:03}", n=n, h=h)
                 for n in (200, 500, 1000) for h in (0, -4, 4)
                 for i in range(args.reps*(1 if h else 2))]
        run(args.folder/"fixed", tasks, assess, args.workers, [__file__, fixed.__file__])
