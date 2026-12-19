"""Paired support comparisons on frozen Phase 1 records or fresh independent data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.revision.inference_study.fixed import generate, NAMES
from experiments.revision.inference_study.report import comparison
from experiments.revision.inference_study.run import manifest
from experiments.revision.inference_study.selection import selection, metrics
from experiments.revision.inference_study.support_search import augment, refit
from experiments.revision.prepare_revision_inputs import encoded, seed_for, write_once


def fresh_tasks():
    for i in range(100):
        for name in NAMES:
            for n in (500, 1000):
                key = f"recovery-{name}-n{n}-r{i:04d}"
                yield dict(id=key, dgm=name, n=n, replication=i,
                           seed=seed_for("support-louis-check-v1", key))


def prepare(records):
    if records is None:
        return [(t, None, None) for t in fresh_tasks()]
    raw = (records/"manifest.json").read_bytes()
    plan = manifest("selection", False)
    version = json.loads(raw)["runtime"]["python"]
    if plan["runtime"]["python"].split(".")[:2] == version.split(".")[:2]:
        plan["runtime"]["python"] = version
    if encoded(plan) != raw:
        raise ValueError("Phase 1 manifest mismatch")
    digest = hashlib.sha256(raw).hexdigest()
    return [(t, records/f"part-{i%plan['shards']:03d}"/(t["id"]+".json"), digest)
            for i, t in enumerate(plan["tasks"])]


def evaluate(item):
    t, path, digest = item
    if path is not None:
        row = json.loads(path.read_bytes())
        if row["task"] != t or row["manifest"] != digest:
            raise ValueError(path)
        r = row["result"]
    else:
        r = selection(t)
    result = dict(task=t, paired=False)
    if "schemes" not in r or not all(s["complete"] for s in r["schemes"].values()):
        return result
    x, y, comps, scaler, truth = generate(t["dgm"], t["n"], 0, t["seed"], support=True)
    f = r["refits"][r["full"]]
    full = dict(pi=np.array(f["pi"]), extras=f["extras"],
                betas=[scaler.beta_to_fit_scale(np.array(b)) for b in f["beta"]])
    candidates = {k: v["loglik"] for k, v in r["refits"].items()}
    a = augment(x, y, comps, full, candidates, t["seed"])
    winners = {k: v["winner"] for k, v in r["schemes"].items()}
    winners.update({"pool_"+k: v for k, v in a["initial"].items()})
    winners.update({"augmented_"+k: v for k, v in a["selected"].items()})

    # Evaluate after all decisions are fixed. The oracle refit is a diagnostic
    # only and may never enter the proposal or ranking functions.
    target = np.array(truth["slope_support"])
    actual = "".join(map(str, target.astype(int).ravel()))
    def score(key):
        active = (np.array(list(key)) == "1").reshape(target.shape)
        return metrics(np.column_stack((np.ones(len(comps), bool), active)), target)
    oracle = candidates.get(actual)
    if oracle is None:
        oracle = refit(x, y, comps, full, actual, t["seed"])
    base = a["initial"]["bic"]
    # Positive means the old winner has a higher criterion than this true-mask fit.
    gap = None if oracle is None else float(2*(oracle-candidates[base]) +
                  (base.count("1")-actual.count("1"))*np.log(len(y)))
    return dict(result, paired=True, diagnostic=a, decisions=winners,
                scores={k: score(v) for k, v in winners.items()},
                proposed_before=actual in candidates,
                proposed_after=actual in candidates or actual in a["proposals"].values(),
                oracle_gap=gap)


def summarise(rows):
    available = [r for r in rows if r["paired"]]
    out = dict(planned=len(rows), paired=len(available))
    if not available:
        return out
    gaps = [r["oracle_gap"] for r in available if r["oracle_gap"] is not None]
    out.update(oracle_fits=len(gaps), oracle_beats_pool=sum(v > 1e-6 for v in gaps),
               skipped=sum(bool(r["diagnostic"]["issues"]) for r in available),
               refit_failures=sum(len(r["diagnostic"]["failed"]) for r in available),
               proposed_before=sum(r["proposed_before"] for r in available),
               proposed_after=sum(r["proposed_after"] for r in available))
    metrics_to_report = ("exact", "sensitivity", "fdp", "empty_component", "tp", "fp")
    out["methods"] = {
        k: {m: comparison([r["scores"][k][m] for r in available]) for m in metrics_to_report}
        for k in available[0]["scores"]}
    out["paired_changes"] = {}
    for first, second in [("pool_bic", "augmented_bic"), ("augmented_bic", "augmented_local")]:
        differences = {m: comparison([float(r["scores"][second][m])-float(r["scores"][first][m])
                                      for r in available]) for m in metrics_to_report}
        out["paired_changes"][second+"_minus_"+first] = differences
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = prepare(args.records)
    if len(set(t["seed"] for t, _, _ in jobs)) != len(jobs):
        raise ValueError("Duplicate seed")
    args.output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(evaluate, jobs), 1):
            task = r["task"]
            write_once(args.output/(task["id"]+".json"), encoded(r))
            groups[task["dgm"], task["n"]].append(r)
            if i % 100 == 0:
                print(i, "of", len(jobs), flush=True)
    summary = [dict(dgm=g, n=n, **summarise(rows)) for (g, n), rows in sorted(groups.items())]
    write_once(args.output/"summary.json", encoded(summary))
