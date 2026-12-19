"""Time the previous and vectorised Louis calls across the analytical library.

Fixed interior evaluation points, not necessarily identified models or MLEs.
The old call gets precomputed memberships. Both use their default inversion
policies with no ridge. Only information matrices are compared.
"""
import argparse
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.special import softmax
from threadpoolctl import threadpool_info

from experiments.revision.benchmark_joint_information import timed, SEED
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.inference import louis_observed_information, vectorized_louis
from mixglm.inference.analytic_blocks import ANALYTIC_FAMILIES
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec


def run(n=300, repeats=5):
    register_defaults()
    register_links()
    groups = {}
    for name in sorted(ANALYTIC_FAMILIES):
        f = FAMILIES.create(name)
        kind = "binary" if name == "bernoulli" else f.support.kind
        groups.setdefault(kind, []).append(name)
    rng = np.random.default_rng(SEED)
    x = np.column_stack((np.ones(n), rng.uniform(-1, 1, (n, 2))))
    off = rng.uniform(-.05, .05, n)
    beta = np.array([[-.24, .12, -.16], [.31, -.18, .21]])
    pi = np.array([.37, .63])
    responses = dict(real=rng.normal(size=n), positive=np.exp(rng.uniform(-.6, .6, n)),
                     binary=np.arange(n) % 2, unit_interval=rng.uniform(.25, .75, n),
                     nonnegative_int=np.arange(n) % 6)
    rows = []
    for kind, members in groups.items():
        y = responses[kind].astype(float)
        for pair in combinations_with_replacement(members, 2):
            comps, extras, parts = [], [], []
            for j, name in enumerate(pair):
                f = FAMILIES.create(name)
                c = ComponentSpec(f, LINKS.create(f.default_link_name))
                ex = f.initialize_extra(y, np.ones(n))
                if name == "skew_normal":
                    ex["shape"] = 1.5
                comps.append(c)
                extras.append(ex)
                mu = c.link.inverse(x @ beta[j] + off)
                parts.append(np.log(pi[j]) + f.loglik_component(y, mu, ex))
            tau = softmax(np.column_stack(parts), axis=1)
            args = dict(y=y, X=x, offset=off, components=comps, pi=pi, betas=beta, extras=extras)
            calls = dict(rowwise=lambda: louis_observed_information(
                **args, tau=tau, ridge=0., derivative_method="analytic").info,
                vectorized=lambda: vectorized_louis(**args).info)
            old, new = calls["rowwise"](), calls["vectorized"]()
            np.testing.assert_allclose(new, old, rtol=1e-8, atol=1e-8)
            raw = {name: [] for name in calls}
            for _ in range(repeats):
                for name in rng.permutation(list(calls)):
                    _, ms = timed(calls[name])
                    raw[name].append(ms)
            rows.append(dict(pair=pair, kind=kind, raw_ms=raw,
                             error=np.max(abs(new-old))/max(1., np.max(abs(old)))))
        print(kind, len(rows), flush=True)
    return dict(n=n, p=x.shape[1], repeats=repeats, rows=rows, seed=SEED,
                python=platform.python_version(), node=platform.node(), numpy=np.__version__,
                scipy=scipy.__version__, threads=[b["num_threads"] for b in threadpool_info()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    a.output.write_text(json.dumps(run(), allow_nan=False) + "\n")
