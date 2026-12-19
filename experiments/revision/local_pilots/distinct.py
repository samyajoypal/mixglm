"""Change only nuisance slopes, preserving both tested coefficients and the fitting protocol."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from experiments.revision.inference_study import fixed, pair_bootstrap
from experiments.revision.inference_study.bootstrap_lr import rank_bounds
from experiments.revision.local_pilots import bounded as d, bounded_joint
from experiments.revision.local_pilots.common import components, run, task
from experiments.revision.prepare_revision_inputs import seed_for
from mixglm.utils.standardize import Standardizer


def coefficients(n, h):
    b = d.fixed_beta(n, h)
    b[1, 3:] = [-.8, .6]
    return b


def experiment(t):
    beta = coefficients(t["n"], t["h"])
    x, y = d.draw(t["n"], t["seed"], beta)
    scaler = Standardizer().fit(x)
    z = scaler.transform(x)
    comps = components(d.NAMES)
    fits = fixed.fit_starts(z, y, comps, t["seed"], fixed.PRIMARY)
    r = fixed.assess(z, y, comps, scaler, dict(beta_input_scale=beta.tolist()), fits)
    pair = bounded_joint.BoundedPair(x)
    if "cov" in r:
        diff = pair.c @ r["theta"] - d.NULL
        cov = pair.c @ r["cov"] @ pair.c.T
        r["joint_null"] = float(chi2.sf(diff @ np.linalg.solve(cov, diff), 2))
    fit = pair.fit(y, save=True)
    if "lr" in fit:
        fit["chi_square"] = float(chi2.sf(fit["lr"], 2))
        if t["draws"]:
            theta = np.array(fit["restricted"]["theta"])
            draws = []
            for child in np.random.SeedSequence(t["boot_seed"]).spawn(t["draws"]):
                try:
                    sample = pair.simulate(theta, np.random.default_rng(child))
                except ValueError as exc:
                    draws.append(dict(error=str(exc)))
                    continue
                draws.append(pair.fit(sample))
            fit.update(draws=draws, bounds=rank_bounds(fit["lr"], draws))
    return dict(scalar=r, joint=fit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    jobs = []
    for i in range(100):
        for n in (200, 500, 1000):
            for h in ((0, -4, 4) if i < 30 else (0,)):
                label = f"n{n}-h{h}-r{i:03}"
                jobs.append(task("wide-location", label, n=n, h=h,
                                 draws=99 if n == 200 and not h else 0,
                                 boot_seed=seed_for("wide-location-boot", label)))
    run(args.folder/"distinct", jobs, experiment, args.workers,
        [__file__, d.__file__, bounded_joint.__file__, fixed.__file__, pair_bootstrap.__file__,
         Path(__file__).with_name("DISTINGUISHABLE.md")])
