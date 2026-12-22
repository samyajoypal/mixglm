"""Freeze independent streams; checkpoint one completed replication per file."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once
from experiments.revision.inference_study.fixed import fixed, NAMES

VERSION = "mixglm-20261218-fixed-v1"
HERE = Path("experiments/revision/inference_study")
GROUPS = ("focus", "extension")
SHARDS = dict(focus=90, extension=120)


def tasks(group, pilot=False):
    """The short seed roster is used only to check stream independence."""
    family = {"focus": NAMES[:1], "extension": NAMES[1:]}[group]
    rows = []
    for dgm in family:
        for n in (200, 500, 1000):
            step = 2 if dgm == "gamma_lognormal" else 4
            for h in (0, -step, step, -2*step, 2*step):
                repetitions = (1 if h else 2) if pilot else (500 if h else 1000)
                for i in range(repetitions):
                    key = f"{group}-{dgm}-n{n}-h{h}-r{i:04d}"
                    seed = seed_for(VERSION, "pilot" if pilot else "main", key)
                    rows.append(dict(id=key, seed=seed, dgm=dgm, n=n, h=h, replication=i,
                                     audit=i % 20 == 0 and (not pilot or h == 0)))
    np.random.default_rng(20261218).shuffle(rows)
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicate seed")
    return rows


def source_manifest():
    files = sorted(Path("src/mixglm").rglob("*.py")) + [
        HERE.parent/"prepare_revision_inputs.py", HERE/"fixed.py", HERE/"run.py"]
    return dict(runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def manifest(group):
    return dict(group=group, pilot=False, version=VERSION, shards=SHARDS[group],
                tasks=tasks(group), **source_manifest())


def process(directory, group, index):
    plan = manifest(group)
    frozen = (directory/"manifest.json").read_bytes()
    if frozen != encoded(plan):
        raise ValueError("Plan, source or runtime changed; do not mix runs")
    digest = hashlib.sha256(frozen).hexdigest()
    if not 0 <= index < plan["shards"]:
        raise ValueError("Invalid shard")
    block = directory / f"part-{index:03d}"
    block.mkdir(parents=True, exist_ok=True)
    with (block/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        for task in plan["tasks"][index::plan["shards"]]:
            path = block / (task["id"]+".json")
            if path.exists():
                prev = json.loads(path.read_text())
                if prev["task"] != task or prev["manifest"] != digest or "result" not in prev:
                    raise ValueError(f"Inconsistent checkpoint {path}")
                continue
            start = time.perf_counter()
            result = fixed(task)
            sec = time.perf_counter()-start
            row = dict(task=task, result=result, seconds=sec, manifest=digest,
                       job=os.environ.get("SLURM_JOB_ID"))
            write_once(path, encoded(row))
            print(task["id"], "audit" if task["audit"] else "ordinary", round(sec, 3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    directory = a.root / a.group
    if a.action == "freeze":
        plan = manifest(a.group)
        write_once(directory/"manifest.json", encoded(plan))
        print(directory, len(plan["tasks"]), plan["shards"])
    else:
        process(directory, a.group, a.index)


if __name__ == "__main__":
    main()
