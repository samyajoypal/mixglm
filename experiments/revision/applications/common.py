"""Shared utilities for the RAND and NHANES analyses."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study.fixed import ComponentSpec, FAMILIES, LINKS
from experiments.revision.prepare_revision_inputs import encoded, seed_for, sha256, write_once


def components(names):
    families = [FAMILIES.create(name) for name in names]
    return [ComponentSpec(f, LINKS.create(f.default_link_name)) for f in families]


def plain(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def run_one(job):
    folder, task, fn, digest = job
    path = folder / (task["id"]+".json")
    if path.exists():
        row = json.loads(path.read_bytes())
        if row["task"] != task or row["manifest"] != digest:
            raise ValueError(f"Inconsistent application checkpoint: {path}")
        return
    start = time.perf_counter()
    result = fn(task)
    row = dict(task=task, result=result, seconds=time.perf_counter()-start, manifest=digest)
    write_once(path, encoded(json.loads(json.dumps(row, default=plain, allow_nan=False))))


def run(folder, tasks, fn, workers, files):
    if not tasks or len(set(t["id"] for t in tasks)) != len(tasks) or workers < 1:
        raise ValueError("Invalid application schedule")
    sources = {str(f): sha256(Path(f).read_bytes()) for f in [__file__, *files]}
    manifest = encoded(dict(tasks=tasks, sources=sources))
    write_once(folder/"manifest.json", manifest)
    jobs = [(folder, t, fn, sha256(manifest)) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(run_one, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(folder.name, i, "/", len(jobs), flush=True)


def task(kind, label, **fields):
    # The seed namespace is fixed by the original fitting runs.
    return dict(id=label, kind=kind, seed=seed_for("bounded-and-applications-pilot-v1", kind, label),
                **fields)
