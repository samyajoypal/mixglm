"""Calibrate raw slopes once, independently of support selection and pilot samples."""
import argparse
from pathlib import Path

import numpy as np

from experiments.revision.inference_study.fixed import generate, NAMES
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index
from mixglm.sim import components as samplers
from mixglm.sim.design import DesignConfig, make_design
from mixglm.sim.mixture import SimComponent, sample_mixture
from mixglm.utils.standardize import Standardizer


POSITIONS = np.array([[1, 4, 8, 12], [2, 4, 10, 12]])
TARGET = np.array([[6., 7., 8., 9.], [8., 6., 9., 7.]])
REFERENCE = 1000
VERSION = "balanced-mixture-support-v1"


def specification(name):
    # Keep intercepts, family parameters, links and proportions of the reference designs.
    _, _, comps, _, truth = generate(name, 10, 0, seed_for(VERSION, "template"), support=True)
    extra = {"gaussian_t": [dict(log_sigma2=0.), dict(log_sigma=0., log_nu_m2=np.log(2.))],
             "gamma_lognormal": [dict(log_shape=np.log(30.)), dict(log_sigma=0.)],
             "poisson_nb2": [{}, dict(log_alpha=np.log(2.))]}[name]
    return comps, truth, extra


def draw(name, n, seed, beta):
    comps, truth, extra = specification(name)
    beta = np.asarray(beta, float)
    rng = np.random.default_rng(seed_for(VERSION, "draw", seed))
    x = make_design(DesignConfig(n=n, p=beta.shape[1], rho=.2), rng)
    parts = []
    for k, c in enumerate(comps):
        if c.link.name == "log" and np.min(x @ beta[k]) <= np.log(1e-12):
            raise ValueError("Sampler would floor a conditional mean")
        sampler = getattr(samplers, c.family.name+"_sampler")
        parts.append(SimComponent(c.family.name, beta[k], c.link,
                                  truth["extras_sampler_scale"][k], sampler))
    pi = np.array(truth["pi"])
    y = sample_mixture(X=x, components=parts, pi=pi, rng=rng).y
    return x, y, comps, pi, extra


def population(name, beta, n, stream):
    x, y, comps, pi, extra = draw(name, n, seed_for(VERSION, name, stream), beta)
    r = vectorized_louis(X=x, y=y, components=comps, pi=pi, betas=list(beta),
                         extras=extra, information_only=True, batch_size=4096)
    info = r.info / n
    np.linalg.cholesky(info)
    diag = np.linalg.inv(info).diagonal()
    idx = _build_index(comps, x.shape[1])
    return np.sqrt(np.stack([diag[b][pos] for b, pos in zip(idx.beta_slices, POSITIONS)])
                   / REFERENCE)


def calibrate(name):
    _, truth, _ = specification(name)
    old = np.array(truth["beta_input_scale"])
    beta = np.zeros_like(old)
    beta[:, 0] = old[:, 0]
    slots = (np.arange(2)[:, None], POSITIONS)
    signed = np.array([np.sign(b[b != 0]) for b in old[:, 1:]]) * TARGET
    beta[slots] = [b[b != 0] for b in old[:, 1:]]
    for step in range(6):
        beta[slots] = signed * population(name, beta, 100000, f"adjust-{step}")
    beta = beta.round(4)
    ratio = abs(beta[slots]) / population(name, beta, 400000, "independent-check")
    if np.max(abs(ratio/TARGET - 1)) > .05:
        raise ValueError(f"{name} missed the 5% design tolerance: {ratio}")
    return dict(beta=beta.tolist(), signal=ratio.tolist(), pi=truth["pi"],
                extras=truth["extras_sampler_scale"])


def sample(task, design):
    name, n, seed = (task[k] for k in ("dgm", "n", "seed"))
    if task["scenario"] == "original":
        x, y, comps, _, truth = generate(name, n, 0, seed, support=True)
        return x, y, comps, np.asarray(truth["slope_support"], bool)
    if task["scenario"] not in ("balanced", "null_second"):
        raise ValueError("Unknown design")
    beta = np.array(design[name]["beta"])
    if task["scenario"] == "null_second":
        beta[1, 1:] = 0.
    x, y, comps, _, _ = draw(name, n, seed, beta)
    return Standardizer().fit(x).transform(x), y, comps, beta[:, 1:] != 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design = {name: calibrate(name) for name in NAMES}
    write_once(args.output, encoded(dict(version=VERSION, reference=REFERENCE,
                                        target=TARGET.tolist(), design=design)))
