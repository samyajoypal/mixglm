"""Independent validation of the Gaussian/t joint bootstrap."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study.bootstrap_lr import experiment, rank_bounds
from experiments.revision.inference_study.bootstrap_report import summarise
from experiments.revision.inference_study.joint_profile import C, NULL
from experiments.revision.inference_study.run import HERE, manifest, tasks
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once


VERSION = "gaussian-t-joint-bootstrap-validation-20261218-v1"
B = 499
SHARDS = 120


def reserved_seeds():
    """Exclude the earlier feasibility samples without fitting them."""
    version = "gaussian-t-joint-bootstrap-20261218-v1"
    for n in (200, 500):
        for h in (0, -8, 8):
            for rep in range(300 if h == 0 else 100):
                key = f"n{n}-h{h}-r{rep:04d}"
                yield seed_for(version, "outer", key)
                yield seed_for(version, "inner", key)


def plan():
    base = manifest("focus")
    sources = base["sources"]
    for name in ("bootstrap_lr.py", "joint_profile.py", "bootstrap_validation.py",
                 "bootstrap_report.py", "report.py", "bootstrap_validation.sbatch",
                 "BOOTSTRAP_VALIDATION.md", "PROTOCOL.md"):
        path = HERE / name
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    prior = list(reserved_seeds())
    prior.extend(t["seed"] for t in base["tasks"])
    prior.extend(t["seed"] for t in tasks("focus", pilot=True))
    if len(set(prior)) != len(prior):
        raise ValueError("Repeated data or bootstrap seed")
    rows = []
    rng = np.random.default_rng(2026121803)
    for n in (200, 500, 1000):
        samples = []
        for h in (0, -8, -4, 4, 8):
            for rep in range(1000 if h == 0 else 500):
                key = f"validation-n{n}-h{h}-r{rep:04d}"
                samples.append(dict(id=key, n=n, h=h, replication=rep,
                                    seed=seed_for(VERSION, "outer", key),
                                    boot_seed=seed_for(VERSION, "inner", key)))
        # A stride of 120 gives every shard 25 samples of each size.
        rng.shuffle(samples)
        rows.extend(samples)
    streams = {r[k] for r in rows for k in ("seed", "boot_seed")}
    if len(streams) != 2*len(rows) or streams.intersection(prior):
        raise ValueError("Non-independent seed plan")
    return dict(version=VERSION, sources=sources, runtime=base["runtime"],
                tasks=rows, shards=SHARDS, draws=B)


def verify(root, local=False):
    raw = (root/"manifest.json").read_bytes()
    expected = plan()
    if local:
        # Allow a Python patch-version difference for read-only local analysis.
        runtime = json.loads(raw)["runtime"]
        if runtime["python"].split(".")[:2] == expected["runtime"]["python"].split(".")[:2]:
            expected["runtime"]["python"] = runtime["python"]
    if encoded(expected) != raw:
        raise ValueError("Validation sources, environment or seed plan changed")
    return expected, hashlib.sha256(raw).hexdigest()


def check_record(row, task, digest):
    if row["task"] != task or row["manifest"] != digest:
        raise ValueError("Incompatible checkpoint")
    r = row["result"]
    if "error" in r:
        if any(k in r for k in ("lr", "draws", "p_bounds")):
            raise ValueError("Failed outer fit has a test result")
        return
    draws = r["draws"]
    if len(draws) != B or any(("lr" in d) == ("error" in d) for d in draws):
        raise ValueError("Incomplete bootstrap")
    values = np.array([r["lr"]] + [d["lr"] for d in draws if "lr" in d])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid LR")
    gap = r["unrestricted"]["ll"] - r["restricted"]["ll"]
    if not np.isfinite(gap) or gap < -1e-6 or abs(r["lr"]-2*max(0., gap)) > 1e-9:
        raise ValueError("Likelihood nesting error")
    if not np.allclose(C @ r["restricted"]["theta"], NULL, rtol=0., atol=1e-9):
        raise ValueError("Incorrect joint null")
    if r["p_bounds"] != rank_bounds(r["lr"], draws):
        raise ValueError("Inconsistent bootstrap ranks")


def worker(root, index):
    frozen, digest = verify(root)
    if not 0 <= index < SHARDS:
        raise ValueError("Invalid shard")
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


def report(root, local=False):
    frozen, digest = verify(root, local=local)
    groups = defaultdict(list)
    if len(list(root.glob("part-*/*.json"))) != len(frozen["tasks"]):
        raise ValueError("Unexpected checkpoint count")
    for i, t in enumerate(frozen["tasks"]):
        groups[t["n"], t["h"]].append((i % SHARDS, t))
    # Summarise one cell at a time instead of retaining 4.49 million draws.
    checksum = hashlib.sha256()
    times, cells = [], []
    for (n, h), items in sorted(groups.items()):
        rows = []
        for shard, task in items:
            raw = (root/f"part-{shard:03d}"/(task["id"]+".json")).read_bytes()
            checksum.update(raw)
            row = json.loads(raw)
            check_record(row, task, digest)
            rows.append(row["result"])
            times.append(row["seconds"])
        cells.append(dict(n=n, h=h, **summarise(rows)))
    return dict(manifest=digest, records_sha256=checksum.hexdigest(), runtime=frozen["runtime"],
                records=len(times), total_seconds=sum(times), median_seconds=float(np.median(times)),
                draws=B, cells=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report"))
    p.add_argument("root", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--local", action="store_true", help="Allow local report on a different Python patch")
    args = p.parse_args()
    if args.action == "freeze":
        frozen = encoded(plan())
        write_once(args.root/"manifest.json", frozen)
        print(hashlib.sha256(frozen).hexdigest(), SHARDS)
    elif args.action == "run":
        worker(args.root, args.index)
    else:
        result = report(args.root, local=args.local)
        write_once(args.root.parent/"bootstrap-validation-summary.json", encoded(result))
        print(result["records"], result["records_sha256"])
