"""Local, checkpointed comparison on Phase 1 and independent pilot datasets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study import pilot_baseline
from experiments.revision.inference_study.fixed import generate
from experiments.revision.inference_study.profile_search import RULES, costs, choose, search, mask_key
from experiments.revision.inference_study.recovery_audit import prepare
from experiments.revision.inference_study.run import HERE
from experiments.revision.inference_study.support_search import augment
from experiments.revision.prepare_revision_inputs import encoded, sha256, write_once


def original(task, path, digest, old):
    row = json.loads(path.read_bytes())
    saved = json.loads((old/path.name).read_bytes())
    if row["task"] != task or saved["task"] != task or row["manifest"] != digest:
        raise ValueError(path)
    if not saved["paired"]:
        return None
    r = row["result"]
    x, y, comps, scaler, truth = generate(task["dgm"], task["n"], 0, task["seed"], support=True)
    f = r["refits"][r["full"]]
    full = dict(pi=np.array(f["pi"]), extras=f["extras"],
                betas=[scaler.beta_to_fit_scale(np.array(b)) for b in f["beta"]])
    return (x, y, comps, np.array(truth["slope_support"]), full,
            {k: v["loglik"] for k, v in r["refits"].items()}, saved["diagnostic"])


def fresh(task, path, digest):
    row = json.loads(path.read_bytes())
    if row["task"] != task or row["manifest"] != digest:
        raise ValueError(path)
    r = row["result"]
    if not r.get("complete"):
        return None
    x, y, comps, truth = pilot_baseline.sample(
        task, json.loads(pilot_baseline.DESIGN.read_bytes())["design"])
    full = r["full"]
    full["pi"] = np.array(full["pi"])
    old = augment(x, y, comps, full, r["refits"], task["seed"])
    return x, y, comps, truth, full, r["refits"], old


def evaluate(task, inputs):
    if inputs is None:
        return dict(issue="incomplete baseline")
    x, y, comps, truth, full, pool, old = inputs
    d = 2*(x.shape[1]-1)
    penalty = {k: costs(len(y), d, k) for k in RULES}
    start = time.perf_counter()
    trial = search(x, y, comps, full, task["seed"])
    elapsed = time.perf_counter()-start
    before = {f"pool_{k}": choose(pool, c) for k, c in penalty.items()}
    for a, ll in old["refits"].items():
        pool[a] = max(pool.get(a, -np.inf), ll)
    before.update({f"previous_{k}": choose(pool, c) for k, c in penalty.items()})
    if before["previous_bic"] != old["selected"]["bic"] or before["pool_bic"] != old["initial"]["bic"]:
        raise ValueError("Incumbents differ from previous analysis")
    if "ll" in trial:
        if abs(trial["initial_ll"]["1"*d]-pool["1"*d]) > 1e-6:
            raise ValueError("Full-model log likelihood mismatch")
        for key, ll in trial["ll"].items():
            pool[key] = max(pool.get(key, -np.inf), ll)
    decisions = dict(before, **trial.get("decisions", {}))
    for k, c in penalty.items():
        decisions["union_"+k] = choose(pool, c)
    return dict(trial=trial, decisions=decisions, truth=mask_key(truth), seconds=elapsed,
                combined_ll=pool)


def worker(args):
    output, digest, task, path, manifest, old = args
    dst = output/(task["id"]+".json")
    if dst.exists():
        prev = json.loads(dst.read_bytes())
        if prev["manifest"] != digest or prev["task"] != task or "result" not in prev:
            raise ValueError(dst)
        return
    data = original(task, path, manifest, old) if old else fresh(task, path, manifest)
    result = evaluate(task, data)
    write_once(dst, encoded(dict(task=task, result=result, manifest=digest)))


def jobs(root, archive, old):
    if archive:
        if old is None:
            raise ValueError("Need the original paired recovery archive")
        return prepare(archive)
    cfg = pilot_baseline.plan()
    raw = (root/"manifest.json").read_bytes()
    if encoded(cfg) != raw:
        raise ValueError("Baseline source mismatch")
    return [(t, root/(t["id"]+".json"), sha256(raw)) for t in cfg["tasks"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path)
    source.add_argument("--archive", type=Path)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = jobs(args.base, args.archive, args.old)
    files = ("profile_search.py", "profile_pilot.py", "support_search.py", "recovery_audit.py")
    plan = encoded(dict(sources={k: sha256((HERE/k).read_bytes()) for k in files},
                        baseline=items[0][2], tasks=[t for t, _, _ in items]))
    write_once(args.output/"manifest.json", plan)
    tasks = [(args.output, sha256(plan), *item, args.old) for item in items]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(worker, tasks), 1):
            if not i % 100 or i == len(tasks):
                print(i, "of", len(tasks), flush=True)
