"""Freeze and run the independent Gaussian/t LR bootstrap in isolated shards."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study.bootstrap_lr import experiment, rank_bounds
from experiments.revision.inference_study.run import HERE, manifest, tasks
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once


VERSION = "gaussian-t-joint-bootstrap-20261218-v1"
B = 99
SHARDS = 60


def plan():
    base = manifest("focus", False)
    sources = base["sources"]
    for name in ("diagnose_joint.py", "joint_profile.py", "bootstrap_lr.py", "bootstrap_pilot.py",
                 "bootstrap.sbatch", "BOOTSTRAP.md"):
        path = HERE / name
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    previous = {t["seed"] for pilot in (False, True) for t in tasks("focus", pilot)}
    rows = []
    for n in (200, 500):
        for h in (0, -8, 8):
            for rep in range(300 if h == 0 else 100):
                key = f"n{n}-h{h}-r{rep:04d}"
                rows.append(dict(id=key, n=n, h=h, replication=rep,
                                 seed=seed_for(VERSION, "outer", key),
                                 boot_seed=seed_for(VERSION, "inner", key)))
    streams = {r[k] for r in rows for k in ("seed", "boot_seed")}
    if len(streams) != 2*len(rows) or streams & previous:
        raise ValueError("Repeated data or bootstrap seed")
    np.random.default_rng(945173).shuffle(rows)
    return dict(version=VERSION, sources=sources, runtime=base["runtime"], tasks=rows,
                shards=SHARDS, draws=B)


def verify(root, local=False):
    raw = (root/"manifest.json").read_bytes()
    archived = json.loads(raw)
    wanted = plan()
    if local:
        wanted["runtime"]["python"] = archived["runtime"]["python"]
    if archived != wanted:
        raise ValueError("Pilot sources, environment or seed plan changed")
    return archived, hashlib.sha256(raw).hexdigest()


def check_record(record, task, digest):
    if record["task"] != task or record["manifest"] != digest:
        raise ValueError("Incompatible checkpoint")
    result = record["result"]
    if "error" in result:
        if "lr" in result or "draws" in result:
            raise ValueError("Invalid failed fit")
        return
    draws = result["draws"]
    if len(draws) != B or any(("lr" in d) == ("error" in d) for d in draws):
        raise ValueError("Incomplete bootstrap")
    for fit in (result, *draws):
        if "lr" in fit and not (np.isfinite(fit["lr"]) and fit["lr"] >= 0):
            raise ValueError("Invalid LR")
    if result["p_bounds"] != rank_bounds(result["lr"], draws):
        raise ValueError("Inconsistent bootstrap ranks")


def worker(root, index):
    frozen, digest = verify(root)
    if not 0 <= index < SHARDS:
        raise ValueError("Invalid index")
    part = root/f"part-{index:03d}"
    part.mkdir(exist_ok=True)
    with (part/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in frozen["tasks"][index::SHARDS]:
            path = part/(task["id"]+".json")
            if path.exists():
                check_record(json.loads(path.read_bytes()), task, digest)
                continue
            start = time.perf_counter()
            result = experiment(task, B)
            row = dict(task=task, result=result, manifest=digest, seconds=time.perf_counter()-start,
                       job=os.environ.get("SLURM_JOB_ID"))
            check_record(row, task, digest)
            write_once(path, encoded(row))
            print(task["id"], round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=int)
    a = parser.parse_args()
    if a.action == "freeze":
        frozen = encoded(plan())
        write_once(a.root/"manifest.json", frozen)
        print(hashlib.sha256(frozen).hexdigest(), SHARDS)
    else:
        worker(a.root, a.index)
