"""Independent check of the two fixed support rankings without a lasso fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from experiments.revision.inference_study import pilot_baseline as base
from experiments.revision.inference_study.balanced_design import sample, VERSION
from experiments.revision.inference_study.fixed import NAMES, PRIMARY, fit_starts
from experiments.revision.inference_study.profile_search import search, mask_key
from experiments.revision.inference_study.recovery_audit import fresh_tasks
from experiments.revision.inference_study.run import HERE, tasks as phase_tasks
from experiments.revision.inference_study.selection import best
from experiments.revision.prepare_revision_inputs import encoded, seed_for, sha256, write_once


def tasks():
    for i in range(50):
        for scenario, sizes in [("original", (1000,)), ("balanced", (500, 1000))]:
            for name in NAMES:
                for n in sizes:
                    key = f"{scenario}-{name}-n{n}-r{i:03d}"
                    yield dict(id=key, scenario=scenario, n=n, dgm=name, replication=i,
                               seed=seed_for(VERSION, "independent-check", key))


def plan():
    jobs = list(tasks())
    old = [*base.tasks(), *phase_tasks("selection"), *fresh_tasks()]
    seeds = [t["seed"] for t in jobs+old]
    seeds.extend(seed_for("evidence-size-check-v1", f"precision-poisson_nb2-n{n}-r{i:04d}")
                 for n in (1000, 3000) for i in range(100))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seed")
    cfg = base.plan()
    for k in ("profile_search.py", "profile_validation.py"):
        cfg["sources"][str(HERE/k)] = sha256((HERE/k).read_bytes())
    cfg["tasks"] = jobs
    return cfg


def run(item):
    root, digest, task = item
    path = root/(task["id"]+".json")
    if path.exists():
        old = json.loads(path.read_bytes())
        if old["task"] != task or old["manifest"] != digest or "result" not in old:
            raise ValueError(path)
        return
    design = json.loads(base.DESIGN.read_bytes())["design"]
    x, y, comps, truth = sample(task, design)
    start = time.perf_counter()
    fit = best(fit_starts(x, y, comps, task["seed"], PRIMARY), comps)
    split = time.perf_counter()
    if fit is None:
        result = dict(issue="no full fit")
    else:
        trial = search(x, y, comps, base.state(fit), task["seed"])
        if "initial_ll" in trial and abs(trial["initial_ll"]["1"*truth.size]-fit.loglik) > 1e-6:
            raise ValueError("Full-model log likelihood mismatch")
        result = dict(trial=trial, decisions=trial.get("decisions", {}), truth=mask_key(truth),
                      seconds=time.perf_counter()-split, full_seconds=split-start)
    write_once(path, encoded(dict(task=task, result=result, manifest=digest)))


def carry_verified(source, dest, cfg, digest):
    """Only import the first pilot revision, which checked the final full fit."""
    raw = (source/"manifest.json").read_bytes()
    old = json.loads(raw)
    key = str(HERE/"profile_validation.py")
    if old["sources"][key] != "8b7e0ce27c3affb28d311d3478ac6d4639118c5338cdba3423d64002e55ab24a":
        raise ValueError("Unexpected validation revision")
    old["sources"][key] = cfg["sources"][key]
    if old != cfg:
        raise ValueError("Source, task or runtime mismatch")
    previous = sha256(raw)
    for t in cfg["tasks"]:
        path = source/(t["id"]+".json")
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        if row["task"] != t or row["manifest"] != previous:
            raise ValueError(path)
        trial = row["result"].get("trial", {})
        for key, ll in trial.get("initial_ll", {}).items():
            if "0" not in key and trial["ll"][key] != ll:
                raise ValueError("Original verification was not equivalent")
        write_once(dest/path.name, encoded(dict(row, manifest=digest, imported_from=previous)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    cfg = plan()
    raw = encoded(cfg)
    write_once(args.output/"manifest.json", raw)
    if args.resume_from:
        carry_verified(args.resume_from, args.output, cfg, sha256(raw))
    items = [(args.output, sha256(raw), t) for t in cfg["tasks"][args.start:args.stop]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(run, items), 1):
            if not i % 45 or i == len(items):
                print(i, "of", len(items), flush=True)
