"""Freeze, checkpoint and audit the paired variable-selection study."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np

from experiments.revision.inference_study import pilot_baseline as base
from experiments.revision.inference_study import profile_validation as val
from experiments.revision.inference_study import selection_summary as summary
from experiments.revision.inference_study.balanced_design import sample
from experiments.revision.inference_study.fixed import NAMES
from experiments.revision.inference_study.paired_selection import experiment
from experiments.revision.inference_study.recovery_audit import fresh_tasks
from experiments.revision.inference_study.run import HERE, tasks as phase_tasks
from experiments.revision.prepare_revision_inputs import encoded, seed_for, sha256, write_once


VERSION = "profile-selection-20261218-v1"
SHARDS = 250
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
CELLS = [(scenario, name, n) for name in NAMES for scenario in ("original", "balanced", "null_second")
         for n in ((1000,) if scenario == "null_second" else (500, 1000))]


def tasks(pilot=False):
    rows = []
    rng = np.random.default_rng(seed_for(VERSION, pilot, "order"))
    for index in range(len(CELLS) if pilot else SHARDS):
        block = []
        for scenario, name, n in ([CELLS[index]] if pilot else CELLS):
            flip = int(rng.integers(2))
            for j in range(1 if pilot else 2):
                rep = 0 if pilot else 2*index+j
                key = f"{scenario}-{name}-n{n}-r{rep:04d}"
                order = ["baseline", "profile"]
                if j != flip:
                    order.reverse()
                block.append(dict(id=key, seed=seed_for(VERSION, pilot, key),
                                  dgm=name, scenario=scenario, n=n, replication=rep,
                                  order=order, shard=index))
        rng.shuffle(block)
        rows.extend(block)
    return rows


def check_streams():
    rows = [*tasks(), *tasks(True), *base.tasks(), *val.tasks(), *fresh_tasks(),
            *phase_tasks("selection"), *phase_tasks("focus"), *phase_tasks("extension")]
    seeds = [t["seed"] for t in rows]
    seeds.extend(seed_for("evidence-size-check-v1", f"precision-poisson_nb2-n{n}-r{i:04d}")
                 for n in (1000, 3000) for i in range(100))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seed")


def plan(pilot=False):
    cfg = val.plan()
    for name in ("support_search.py", "recovery_audit.py", "profile_report.py",
                 "paired_selection.py", "selection_summary.py", "selection_study.py",
                 "report.py", "launch_selection.sh", "selection_study.sbatch",
                 "SELECTION_STUDY.md", "PROFILE_SELECTION.md"):
        path = HERE/name
        cfg["sources"][str(path)] = sha256(path.read_bytes())
    cfg.update(version=VERSION, pilot=pilot, shards=len(CELLS) if pilot else SHARDS,
               tasks=tasks(pilot), threads={v: "1" for v in THREADS})
    return cfg


def verify(root, pilot=False, local=False):
    raw = (root/"manifest.json").read_bytes()
    expected = plan(pilot)
    if local:
        py = json.loads(raw)["runtime"]["python"]
        if expected["runtime"]["python"].split(".")[:2] == py.split(".")[:2]:
            expected["runtime"]["python"] = py
    if encoded(expected) != raw:
        raise ValueError("Manifest differs from source, environment or protocol")
    return expected, sha256(raw)


def design():
    return json.loads(base.DESIGN.read_bytes())["design"]


def preflight():
    check_streams()
    d = design()
    roster = tasks()
    for task in roster:
        x, y, comps, truth = sample(task, d)
        if (x.shape != (task["n"], 20) or not np.isfinite(y).all() or
                np.linalg.matrix_rank(x) < 20 or not np.all(x[:, 0] == 1) or
                truth.sum(axis=1).tolist() != [4, 0 if task["scenario"] == "null_second" else 4]):
            raise ValueError(task)
        for c in comps:
            c.family.support.validate_y(y)
    print("Preflight passed:", len(roster), "samples,", sha256(encoded(roster)))


def checkpoint(root, t):
    return root/f"part-{t['shard']:03d}"/(t["id"]+".json")


def check(row, task, digest, d):
    if (row["task"] != task or row["manifest"] != digest or not row["host"] or
            row["result_hash"] != sha256(encoded(row["result"]))):
        raise ValueError(f"Incompatible checkpoint: {task['id']}")
    return summary.check(row["result"], task, d)


def worker(root, cfg, digest, index):
    if not 0 <= index < cfg["shards"]:
        raise ValueError("Invalid shard")
    if any(os.getenv(k) != v for k, v in cfg["threads"].items()):
        raise ValueError("Use the frozen single-thread environment")
    d = design()
    items = [t for t in cfg["tasks"] if t["shard"] == index]
    folder = checkpoint(root, items[0]).parent
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in items:
            dst = checkpoint(root, task)
            if dst.exists():
                check(json.loads(dst.read_bytes()), task, digest, d)
                continue
            start = time.perf_counter()
            result = experiment(task, d)
            row = dict(task=task, result=result, manifest=digest, result_hash=sha256(encoded(result)),
                       seconds=time.perf_counter()-start, host=socket.gethostname(),
                       job=os.environ.get("SLURM_JOB_ID"), array=os.environ.get("SLURM_ARRAY_JOB_ID"))
            check(row, task, digest, d)
            write_once(dst, encoded(row))
            print(task["id"], round(row["seconds"], 2), flush=True)


def report(root, cfg, digest):
    d = design()
    if len(list(root.glob("part-*/*.json"))) != len(cfg["tasks"]):
        raise ValueError("Incomplete or unexpected record count")
    groups = defaultdict(list)
    for t in cfg["tasks"]:
        groups[t["scenario"], t["dgm"], t["n"]].append(t)
    checksum = hashlib.sha256()
    seconds, cells = [], []
    for (scenario, name, n), jobs in sorted(groups.items()):
        rows, scores = [], []
        for task in jobs:
            raw = checkpoint(root, task).read_bytes()
            checksum.update(raw)
            row = json.loads(raw)
            scores.append(check(row, task, digest, d))
            seconds.append(row["seconds"])
            rows.append(row)
        cells.append(dict(scenario=scenario, dgm=name, n=n, **summary.cell(rows, scores)))
    output = dict(version=VERSION, pilot=cfg["pilot"], records=len(seconds), manifest=digest,
                  records_sha256=checksum.hexdigest(), total_seconds=sum(seconds), cells=cells)
    write_once(root.parent/(root.name+"-summary.json"), encoded(output))
    print("Verified", len(seconds), "records", checksum.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report", "pilot", "preflight"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--local", action="store_true", help="Allow Python patch differences in reporting")
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
        return
    pilot = args.action == "pilot"
    root = args.root/("selection-check" if pilot else "selection")
    if args.action == "freeze" or pilot:
        check_streams()
        write_once(root/"manifest.json", encoded(plan(pilot)))
    cfg, digest = verify(root, pilot, args.action == "report" and args.local)
    if args.action == "freeze":
        print(VERSION, digest, cfg["shards"], len(cfg["tasks"]))
    elif args.action == "run":
        worker(root, cfg, digest, args.index)
    else:
        if pilot:
            with ProcessPoolExecutor(args.workers) as pool:
                work = [pool.submit(worker, root, cfg, digest, i) for i in range(cfg["shards"])]
                for future in work:
                    future.result()
        report(root, cfg, digest)


if __name__ == "__main__":
    main()
