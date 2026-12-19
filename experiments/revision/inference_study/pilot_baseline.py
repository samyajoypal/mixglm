"""Freeze paired lasso and unpenalised full fits before the pilot comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study import selection as sel
from experiments.revision.inference_study.balanced_design import sample, VERSION
from experiments.revision.inference_study.fixed import NAMES, PRIMARY, fit_starts
from experiments.revision.inference_study.run import HERE, manifest
from experiments.revision.prepare_revision_inputs import encoded, seed_for, sha256, write_once
from mixglm.em.responsibilities import compute_responsibilities


DESIGN = HERE/"balanced_design.json"


def tasks():
    for i in range(30):
        for scenario, sizes in [("balanced", (500, 1000)), ("null_second", (1000,))]:
            if scenario == "null_second" and i >= 12:
                continue
            for name in NAMES:
                for n in sizes:
                    key = f"{scenario}-{name}-n{n}-r{i:03d}"
                    yield dict(id=key, scenario=scenario, dgm=name, n=n, replication=i,
                               seed=seed_for(VERSION, "local-pilot", key))


def state(fit):
    return dict(pi=fit.pi.tolist(), betas=np.asarray(fit.betas).tolist(), extras=fit.extras)


def lasso_pool(x, y, comps, full, seed):
    # Use the frozen Phase 1 path and refit rules with data supplied by the pilot.
    dense = np.ones_like(full.betas, dtype=bool)
    empty = dense.copy()
    empty[:, 1:] = False
    null = sel.best(fit_starts(x, y, sel.restricted_components(comps, empty),
                               seed, PRIMARY), comps)
    if null is None:
        return dict(issue="no null fit")
    weights, gradient, _ = sel.freeze_scores(x, y, comps, full, null)
    parents = {}

    def add(mask, fit):
        _, ll = compute_responsibilities(y=y, X=x, components=comps, **sel.state(fit, mask))
        key = sel.key(mask)
        if key not in parents or ll > parents[key][0]:
            parents[key] = (ll, mask, fit)
        return key

    dense_key, empty_key = add(dense, full), add(empty, null)
    paths = {}
    for label, w in (("ordinary", np.ones_like(weights)), ("scaled", weights)):
        _, fits = sel.path(x, y, comps, seed, w, gradient, full, null)
        paths[label] = [add(sel.support(f), f) if f is not None else None for _, f in fits]
    refits = {}
    for key, (baseline, mask, parent) in parents.items():
        restricted = sel.restricted_components(comps, mask)
        warm = sel.try_warm(x, y, restricted, seed, parent, mask)
        cold = ([full] if key == dense_key else [null] if key == empty_key
                else fit_starts(x, y, restricted, seed, 2))
        fit = sel.best([warm, *cold], restricted)
        if fit is not None and fit.loglik >= baseline - 1e-6:
            refits[key] = float(fit.loglik)
            if key == dense_key:
                full = fit
    complete = len(refits) == len(parents) and all(None not in p for p in paths.values())
    return dict(paths=paths, complete=complete, refits=refits, full=state(full))


def work(args):
    root, digest, task = args
    path = root/(task["id"]+".json")
    if path.exists():
        old = json.loads(path.read_bytes())
        if old["task"] != task or old["manifest"] != digest or "result" not in old:
            raise ValueError(path)
        return
    x, y, comps, _ = sample(task, json.loads(DESIGN.read_bytes())["design"])
    start = time.perf_counter()
    full = sel.best(fit_starts(x, y, comps, task["seed"], PRIMARY), comps)
    split = time.perf_counter()
    if full is None:
        res = dict(issue="no full fit")
    else:
        res = lasso_pool(x, y, comps, full, task["seed"])
        res.setdefault("full", state(full))
        res["initial"] = state(full)
        res["initial_ll"] = float(full.loglik)
    write_once(path, encoded(dict(task=task, result=res, manifest=digest,
                                  full_seconds=split-start, path_seconds=time.perf_counter()-split)))


def plan():
    base = manifest("selection", False)
    for p in (DESIGN, HERE/"balanced_design.py", HERE/"pilot_baseline.py"):
        base["sources"][str(p)] = sha256(p.read_bytes())
    jobs = list(tasks())
    if len(set(t["seed"] for t in jobs+base["tasks"])) != len(jobs)+len(base["tasks"]):
        raise ValueError("Seed collision")
    return dict(tasks=jobs, runtime=base["runtime"], sources=base["sources"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = plan()
    raw = encoded(cfg)
    write_once(args.output/"manifest.json", raw)
    jobs = [(args.output, sha256(raw), t) for t in cfg["tasks"]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(work, jobs), 1):
            if i % 18 == 0:
                print(i, "of", len(jobs), flush=True)
