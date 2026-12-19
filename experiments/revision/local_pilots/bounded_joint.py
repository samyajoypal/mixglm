"""Diagnostic bootstrap of the joint restriction on the pilot's original samples."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2

from experiments.revision.inference_study import pair_bootstrap
from experiments.revision.inference_study.bootstrap_lr import LOGIT_MAX, rank_bounds
from experiments.revision.local_pilots import bounded as d
from experiments.revision.local_pilots.common import components, run, task
from experiments.revision.prepare_revision_inputs import seed_for
from mixglm.em.observed_polish import ObservedObjective
from mixglm.inference.louis import _build_index


class BoundedPair(pair_bootstrap.Pair):
    """Reuse the frozen solver, tangent information and nesting checks."""
    def __init__(self, x):
        self.x, self.comps = x, components(d.NAMES)
        self.count = False
        self.target = d.NULL
        idx = _build_index(self.comps, x.shape[1])
        self.beta, self.extra = idx.beta_slices, idx.extra_slices
        self.eye = np.eye(len(idx.names))
        first, second = [np.arange(s.start+1, s.start+3) for s in self.beta]
        self.c = self.eye[first] - self.eye[second]
        self.anchor = self.c.T @ self.target / 2
        self.tangent = np.delete(self.eye, second, axis=1)
        self.tangent[:, first] = (self.eye[first]+self.eye[second].copy()).T/np.sqrt(2)
        self.bounds = [(-LOGIT_MAX, LOGIT_MAX)]
        for comp in self.comps:
            self.bounds.extend([(None, None)]*x.shape[1])
            self.bounds.extend(comp.family.bounds_extra()[k] for k in comp.family.extra_param_names)
        self.restricted_bounds = [b for i, b in enumerate(self.bounds) if i not in second]

    def starts(self, y):
        z = logit(y)
        t = np.zeros(len(self.eye))
        for group in np.array_split(np.argsort(y), 2), np.array_split(np.argsort(y), 2)[::-1]:
            for j, rows in enumerate(group):
                b = np.linalg.lstsq(self.x[rows], z[rows], rcond=None)[0]
                t[self.beta[j]] = b
                sd = max(.1, np.std(z[rows]-self.x[rows] @ b))
                m = expit(b[0])
                t[self.extra[j]] = np.log(1/(m*(1-m)*sd**2) if j == 0 else sd)
            yield t.copy()

    def objective(self, y):
        start = self.params(next(self.starts(y)))
        obj = ObservedObjective(y, self.x, self.comps, **start, offset=np.zeros(len(y)), min_pi=0.)
        return obj.value_gradient

    def simulate(self, theta, rng):
        params = self.params(theta)
        phi, sigma = np.exp(theta[[s.start for s in self.extra]])
        return d.responses(self.x, params["betas"], params["pi"], phi, sigma, rng)


def experiment(t):
    x, y = d.draw(t["n"], t["seed"], d.fixed_beta(t["n"], t["h"]))
    pair = BoundedPair(x)
    fit = pair.fit(y, save=True)
    if "lr" not in fit:
        return fit
    theta = np.array(fit["restricted"]["theta"])
    children = np.random.SeedSequence(t["boot_seed"]).spawn(t["draws"])
    draws = []
    for child in children:
        try:
            sample = pair.simulate(theta, np.random.default_rng(child))
        except ValueError as exc:
            draws.append(dict(error=str(exc)))
            continue
        draws.append(pair.fit(sample))
    return dict(fit, chi_square=float(chi2.sf(fit["lr"], 2)), draws=draws,
                bounds=rank_bounds(fit["lr"], draws))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--draws", type=int, default=99)
    args = p.parse_args()
    # Paired diagnostic, not independent validation. Include all n=200 pilot samples.
    jobs = []
    for h in (0, -4, 4):
        for i in range(20 if h else 40):
            cell = task("fixed", f"n200-h{h}-r{i:03}", n=200, h=h)
            jobs.append(dict(cell, draws=args.draws, boot_seed=seed_for("D-joint", cell["seed"])))
    run(args.folder/"joint", jobs, experiment, args.workers, [__file__, d.__file__, pair_bootstrap.__file__])
