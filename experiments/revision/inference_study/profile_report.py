"""Verify pilot checkpoints, then report paired effects and failure denominators."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.revision.inference_study import pilot_baseline as base
from experiments.revision.inference_study import profile_validation as val
from experiments.revision.inference_study.profile_search import RULES, costs, choose, mask_key
from experiments.revision.inference_study.report import comparison
from experiments.revision.inference_study.run import HERE, tasks
from experiments.revision.inference_study.selection import metrics
from experiments.revision.prepare_revision_inputs import encoded, sha256, write_once


def verify(result, task, design):
    if "issue" in result:
        return {}
    if task.get("scenario", "original") == "original":
        target = np.zeros((2, 19), bool)
        target[0, :4] = target[1, 4:8] = True
    else:
        target = np.array(design[task["dgm"]]["beta"])[:, 1:] != 0
        if task["scenario"] == "null_second":
            target[1] = False
    if mask_key(target) != result["truth"]:
        raise ValueError("Support mismatch")
    trial, decisions = result["trial"], result["decisions"]
    for rule in RULES:
        cost = costs(task["n"], target.size, rule)
        for label, ll in [("initial", trial.get("initial_ll")), ("exchange", trial.get("exchanged_ll")),
                          ("profile", trial.get("ll")), ("union", result.get("combined_ll"))]:
            if ll and choose(ll, cost) != decisions[label+"_"+rule]:
                raise ValueError("Ranking mismatch")
    for before, after in (("initial_ll", "exchanged_ll"), ("exchanged_ll", "ll")):
        for key, ll in trial.get(before, {}).items():
            if trial[after][key] < ll:
                raise ValueError("Incumbent lost")
    out = {}
    for label, key in decisions.items():
        if set(key) - {"0", "1"} or len(key) != target.size:
            raise ValueError(key)
        active = (np.array(list(key)) == "1").reshape(target.shape)
        m = metrics(np.column_stack((np.ones(2, bool), active)), target)
        out[label] = {k: m[k] for k in ("exact", "sensitivity", "fdp", "tp", "fp", "empty_component")}
        out[label].update(first_tp=m["component_tp"][0], second_tp=m["component_tp"][1],
                          second_active=bool(active[1].any()), reversed=bool(np.array_equal(active[::-1], target)))
    return out


def summarise(rows, scores):
    planned = len(rows)
    stats = {}
    for key in sorted({k for r in scores for k in r}):
        subset = [r[key] for r in scores if key in r]
        count = sum(int(m["exact"]) for m in subset)
        stats[key] = dict(available=len(subset), exact=count, per_planned=count/planned,
                          conditional={m: comparison([float(s[m]) for s in subset]) for m in subset[0]})
    pairs = [("previous_bic", "union_bic"), ("previous_bic", "union_ebic"),
             ("previous_bic", "profile_bic"), ("previous_bic", "profile_ebic"),
             ("pool_bic", "previous_bic"), ("pool_bic", "profile_ebic"),
             ("profile_bic", "profile_ebic"), ("union_bic", "union_ebic")]
    for k in RULES:
        pairs.extend((a+"_"+k, b+"_"+k) for a, b in [
            ("conditional", "observed"), ("initial", "exchange"), ("exchange", "profile"),
            ("initial", "profile"), ("profile", "union"), ("previous", "union")])
    changes = {}
    for a, b in pairs:
        both = [r for r in scores if a in r and b in r]
        if not both:
            continue
        change = {m: comparison([float(r[b][m])-float(r[a][m]) for r in both])
                  for m in ("exact", "sensitivity", "fdp", "second_active")}
        change.update(corrected=sum(not r[a]["exact"] and r[b]["exact"] for r in both),
                      lost=sum(r[a]["exact"] and not r[b]["exact"] for r in both))
        changes[b+"_minus_"+a] = change
    included = [r["trial"] for r in rows if "ll" in r.get("trial", {})]
    return dict(planned=planned, methods=stats, paired=changes,
                issues=Counter(r.get("issue") or r["trial"].get("issue") for r in rows
                               if "issue" in r or "issue" in r["trial"]),
                boundary=sum(bool(r["conditional_boundary"]) for r in included),
                failed_refits=sum(len(r["failed"]) for r in included),
                transfers=sum(len(r["transfers"]) for r in included),
                failed_transfers=sum(t["ll"] is None for r in included for t in r["transfers"]),
                elapsed=sum(r.get("seconds", 0.)+r.get("full_seconds", 0.) for r in rows))


def report(root, group):
    design = json.loads(base.DESIGN.read_bytes())["design"]
    directory = root/group
    if group == "validation" and (root/"validation_checked").is_dir():
        directory = root/"validation_checked"
    raw = (directory/"manifest.json").read_bytes()
    cfg = json.loads(raw)
    expected = (val.plan()["tasks"] if group == "validation" else
                list(base.tasks()) if group == "pilot" else tasks("selection"))
    if cfg["tasks"] != expected or len(list(directory.glob("*-r*.json"))) != len(expected):
        raise ValueError("Task roster or record count mismatch")
    legacy = False
    for name, fingerprint in cfg["sources"].items():
        path = Path(name) if "/" in name else HERE/name
        if (name == "profile_pilot.py" and fingerprint ==
                "5cad077743f667616867be0827931c20f8ddef54275207ad5a4a549cec6d6e56"):
            legacy = True
            continue
        if sha256(path.read_bytes()) != fingerprint:
            raise ValueError(path)
    digest = sha256(raw)
    grouped = defaultdict(list)
    for t in expected:
        row = json.loads((directory/(t["id"]+".json")).read_bytes())
        if row["task"] != t or row["manifest"] != digest:
            raise ValueError(t)
        r = row["result"]
        if legacy and "ll" in r.get("trial", {}):
            full = "1"*len(r["truth"])
            if r["trial"]["ll"][full] != r["trial"]["initial_ll"][full]:
                raise ValueError("Full fit changed in legacy verification")
        grouped[t.get("scenario", "original"), t["dgm"], t["n"]].append((r, verify(r, t, design)))
    return [dict(scenario=sc, dgm=name, n=n, **summarise(*zip(*data)))
            for (sc, name, n), data in sorted(grouped.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {group: report(args.root, group) for group in ("archive", "pilot", "validation")}
    write_once(args.output, encoded(results))
