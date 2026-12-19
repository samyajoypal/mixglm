"""Freeze, checkpoint and verify the two independent Phase 2 arrays."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.revision.inference_study.bootstrap_lr import rank_bounds
from experiments.revision.inference_study.bootstrap_report import paired, decision
from experiments.revision.inference_study.joint_profile import CRITICAL
from experiments.revision.inference_study.pair_bootstrap import TARGET, experiment
from experiments.revision.inference_study.report import rate
from experiments.revision.inference_study.run import HERE, manifest
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once


VERSION = "mixglm-pair-bootstrap-20261218-v1"
SHARDS = 150


def samples(name, pilot):
    rows = []
    step = 2 if name == "gamma_lognormal" else 4
    rng = np.random.default_rng(seed_for(VERSION, name, pilot, "shuffle"))
    for n in (200, 500, 1000):
        size = []
        for h in (0, -step, step, -2*step, 2*step):
            number = (10 if pilot else 1000) if not h else (5 if pilot else 500)
            for rep in range(number):
                key = f"{name}-n{n}-h{h}-r{rep:04d}"
                seed = seed_for(VERSION, pilot, key, "outer")
                boot = seed_for(VERSION, pilot, key, "bootstrap")
                size.append(dict(id=key, n=n, dgm=name, h=h, replication=rep,
                                 seed=seed, boot_seed=boot))
        rng.shuffle(size)
        rows.extend(size)
    return rows


def plan(name, pilot):
    base = manifest("focus", False)
    sources = base["sources"]
    for file in ("bootstrap_lr.py", "bootstrap_report.py", "bootstrap_pilot.py",
                 "report.py", "joint_profile.py", "diagnose_joint.py", "pair_bootstrap.py",
                 "pair_study.py", "pair_study.sbatch", "PAIR_BOOTSTRAP.md", "PROTOCOL.md"):
        path = HERE/file
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = samples(name, pilot)
    if len({r[k] for r in rows for k in ("seed", "boot_seed")}) != 2*len(rows):
        raise ValueError("Repeated random stream")
    return dict(version=VERSION, dgm=name, pilot=pilot, runtime=base["runtime"], sources=sources,
                tasks=rows, shards=6 if pilot else SHARDS, draws=99 if pilot else 499)


def verify(root, name, pilot, local=False):
    raw = (root/"manifest.json").read_bytes()
    expected = plan(name, pilot)
    if local:
        version = json.loads(raw)["runtime"]["python"]
        if version.split(".")[:2] == expected["runtime"]["python"].split(".")[:2]:
            expected["runtime"]["python"] = version
    if raw != encoded(expected):
        raise ValueError("Changed source, environment or experiment plan")
    return expected, hashlib.sha256(raw).hexdigest()


def check(row, task, digest, draws):
    if row["manifest"] != digest or row["task"] != task:
        raise ValueError("Incompatible checkpoint")
    r = row["result"]
    if "error" in r:
        if any(k in r for k in ("lr", "draws", "p_bounds")):
            raise ValueError("Failed fit with a reported test")
        return
    values = r["draws"]
    if len(values) != draws or any(("lr" in v) == ("error" in v) for v in values):
        raise ValueError("Incomplete bootstrap")
    stats = np.array([r["lr"]]+[d["lr"] for d in values if "lr" in d])
    if not np.isfinite(stats).all() or stats.min() < 0:
        raise ValueError("Invalid LR")
    if r["p_bounds"] != rank_bounds(r["lr"], values):
        raise ValueError("Incorrect exceedance count")
    gap = r["unrestricted"]["ll"]-r["restricted"]["ll"]
    if not np.isfinite(gap) or gap < -1e-6 or abs(2*max(0., gap)-r["lr"]) > 1e-6:
        raise ValueError("Likelihood nesting error")
    count = task["dgm"] == "poisson_nb2"
    second = 7 if count else 8
    theta = np.array(r["restricted"]["theta"])
    if not np.allclose(theta[2:4]-theta[second:second+2], TARGET[task["dgm"]], rtol=0., atol=1e-9):
        raise ValueError("Null not satisfied")
    if ("wald" in r) == ("unrestricted_alpha" in r):
        raise ValueError("Inconsistent Wald eligibility")
    if "wald" in r and not (np.isfinite(r["wald"]) and r["wald"] >= 0):
        raise ValueError("Invalid Wald statistic")


def worker(root, frozen, digest, index):
    if not 0 <= index < frozen["shards"]:
        raise ValueError("Unknown task index")
    part = root/f"part-{index:03d}"
    part.mkdir(exist_ok=True)
    with (part/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in frozen["tasks"][index::frozen["shards"]]:
            path = part/(task["id"]+".json")
            if path.exists():
                check(json.loads(path.read_bytes()), task, digest, frozen["draws"])
                continue
            start = time.perf_counter()
            fit = experiment(task, frozen["draws"])
            row = dict(task=task, result=fit, seconds=time.perf_counter()-start,
                       manifest=digest, job=os.environ.get("SLURM_JOB_ID"))
            check(row, task, digest, frozen["draws"])
            write_once(path, encoded(row))
            print(task["id"], round(row["seconds"], 2), flush=True)


def endpoint(r):
    return "restricted_alpha" in r or "unrestricted_alpha" in r


def counts(fits):
    return dict(total=len(fits), failed=sum("error" in r for r in fits),
                reasons=dict(Counter(r["error"] for r in fits if "error" in r)),
                endpoint_pairs=sum(endpoint(r) for r in fits if "lr" in r),
                endpoints={k: sum(k in r for r in fits if "lr" in r)
                           for k in ("restricted_alpha", "unrestricted_alpha")})


def summarise(rows):
    valid = [r for r in rows if "lr" in r]
    inner = [d for r in valid for d in r["draws"]]
    return dict(outer=counts(rows), inner=counts(inner),
                bootstrap=rate([decision(r) for r in valid if decision(r) is not None], len(rows)),
                lr=rate([r["lr"] > CRITICAL for r in valid], len(rows)),
                wald=rate([r["wald"] > CRITICAL for r in valid if "wald" in r], len(rows)),
                paired=paired(valid), interior=paired([r for r in valid if not endpoint(r)]),
                boundary=paired([r for r in valid if endpoint(r)]),
                reversed=paired([r for r in valid if r["reversed"]]),
                draws_failed_per_parent=dict(Counter(sum("error" in d for d in r["draws"])
                                                     for r in valid)))


def report(root, frozen, digest):
    if len(list(root.glob("part-*/*.json"))) != len(frozen["tasks"]):
        raise ValueError("Unexpected checkpoint count")
    groups = defaultdict(list)
    for i, t in enumerate(frozen["tasks"]):
        groups[t["n"], t["h"]].append((i % frozen["shards"], t))
    cells, seconds = [], []
    checksum = hashlib.sha256()
    for (n, h), items in sorted(groups.items()):
        rows = []
        for shard, task in items:
            path = root/f"part-{shard:03d}"/(task["id"]+".json")
            raw = path.read_bytes()
            checksum.update(raw)
            row = json.loads(raw)
            check(row, task, digest, frozen["draws"])
            rows.append(row["result"])
            seconds.append(row["seconds"])
        cells.append(dict(n=n, h=h, **summarise(rows)))
    return dict(dgm=frozen["dgm"], pilot=frozen["pilot"], runtime=frozen["runtime"],
                manifest=digest, records_sha256=checksum.hexdigest(), records=len(seconds),
                draws=frozen["draws"], total_seconds=sum(seconds),
                median_seconds=float(np.median(seconds)), cells=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "report", "pilot"))
    p.add_argument("directory", type=Path)
    p.add_argument("name", choices=TARGET)
    p.add_argument("--index", type=int)
    p.add_argument("--workers", type=int, default=3, help="Local pilot only")
    p.add_argument("--local", action="store_true", help="Allow local report on a different Python patch")
    args = p.parse_args()
    pilot = args.action == "pilot"
    dest = args.directory/(args.name+("-pilot" if pilot else ""))
    if args.action == "freeze" or pilot:
        write_once(dest/"manifest.json", encoded(plan(args.name, pilot)))
    frozen, digest = verify(dest, args.name, pilot, local=args.action == "report" and args.local)
    if args.action == "freeze":
        print(args.name, digest, frozen["shards"], len(frozen["tasks"]))
    elif args.action == "run":
        worker(dest, frozen, digest, args.index)
    else:
        if pilot:
            with ProcessPoolExecutor(args.workers) as pool:
                jobs = [pool.submit(worker, dest, frozen, digest, i) for i in range(frozen["shards"])]
                for job in jobs:
                    job.result()
        result = report(dest, frozen, digest)
        write_once(dest.parent/(dest.name+"-summary.json"), encoded(result))
        print(result["records"], result["records_sha256"])
