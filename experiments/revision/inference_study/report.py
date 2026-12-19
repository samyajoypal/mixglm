"""Verify each planned checkpoint and report operating characteristics by cell."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from experiments.revision.inference_study.run import GROUPS, manifest
from experiments.revision.prepare_revision_inputs import encoded


def mean(values):
    return float(np.mean(values)) if len(values) else None


def comparison(values):
    return dict(n=len(values), mean=mean(values),
                mcse=float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values)>1 else None)


def rate(decisions, planned):
    m, count = len(decisions), int(sum(decisions))
    ci = list(binomtest(count, m).proportion_ci(method="wilson")) if m else None
    return dict(n=m, count=count, rate=mean(decisions), wilson95=ci,
                mcse=float(np.sqrt((count/m)*(1-count/m)/m)) if m else None,
                missing_bounds=[count/planned, (count+planned-m)/planned])


def summarise_tests(results, n, h):
    fits = [r["primary"] for r in results]
    paired = [r for r in fits if "lr" in r and "wald" in r]
    usable = [r for r in fits if "wald" in r]
    planned = len(fits)
    errors = [r["delta"]-h/np.sqrt(n) for r in usable]
    tests = {}
    for method in ("wald", "lr", "joint_truth"):
        ps = [r[method] for r in fits if method in r]
        if not all(0 <= p <= 1 for p in ps):
            raise ValueError("Invalid test probability")
        tests[method] = rate([p < .05 for p in ps], planned)
    extended = [(r["primary"], r["extended"]) for r in results if "extended" in r]
    both = [(a, b) for a, b in extended if "loglik" in a and "loglik" in b]
    gains = [b["loglik"]-a["loglik"] for a, b in both]
    if any(v < -1e-8 for v in gains):
        raise ValueError("Likelihood declined with nested starts")
    audit = dict(planned=len(extended), both_converged=len(both),
                 improved=sum(v > 1e-4 for v in gains), max_gain=max(gains, default=None))
    for m in ("wald", "lr"):
        eligible = [(a, b) for a, b in extended if m in a and m in b]
        audit[m] = dict(eligibility_changes=sum((m in a) != (m in b) for a, b in extended),
                        both=len(eligible), decisions_changed=sum(
                            (a[m] < .05) != (b[m] < .05) for a, b in eligible))
    return dict(planned=planned, eligible=len(usable), tests=tests, audit=audit,
                wald_vs_lr=comparison([int(r["wald"] < .05)-int(r["lr"] < .05) for r in paired]),
                paired_wald=rate([r["wald"] < .05 for r in paired], planned),
                paired_lr=rate([r["lr"] < .05 for r in paired], planned),
                conditional_coverage=rate([r["covered"] for r in usable], planned),
                coverage_over_planned=sum(r["covered"] for r in usable)/planned,
                bias=mean(errors), empirical_sd=float(np.std(errors, ddof=1)) if len(errors)>1 else None,
                estimated_se=mean([r["se"] for r in usable]),
                reversed=sum(r.get("reversed_distance", False) for r in fits),
                fitted=sum("loglik" in r for r in fits),
                reversed_eligible=sum(r["reversed_distance"] for r in usable),
                wald_issues=dict(Counter(i for r in fits for i in r["issues"])),
                lr_additional_issues=dict(Counter(r["lr_issue"] for r in fits if "lr_issue" in r)))


def summarise_selection(results):
    metrics = ("exact", "sensitivity", "fdp", "tp", "fp", "empty_component")
    schemes = {}
    paired = []
    for name in ("ordinary", "scaled"):
        paths = [(r, r["schemes"][name]) for r in results if "schemes" in r]
        complete = [(r, s) for r, s in paths if s["complete"]]
        winners = [r["refits"][s["winner"]] for r, s in complete]
        schemes[name] = dict(complete=len(complete), available_paths=len(paths),
            upper_not_empty=sum(not s["end_empty"] for _, s in paths),
            upper_only=sum(s["upper_only"] for _, s in complete),
            near_bound=sum(f["near_bound"] for f in winners),
            intercept_only=sum(s["winner"] == r["intercept_only"] for r, s in complete),
            full=sum(s["winner"] == r["full"] for r, s in complete),
            exact_over_planned=sum(f["metrics"]["exact"] for f in winners)/len(results),
            component_active=[mean([w["metrics"]["active"][k] for w in winners]) for k in (0, 1)],
            metrics={m: comparison([w["metrics"][m] for w in winners]) for m in metrics})
    for r in results:
        if "schemes" in r and all(s["complete"] for s in r["schemes"].values()):
            paired.append([r["refits"][r["schemes"][m]["winner"]]["metrics"]
                           for m in ("ordinary", "scaled")])
    return dict(planned=len(results), schemes=schemes,
                issues=dict(Counter(r["issue"] for r in results if "issue" in r)),
                paired_scaled_minus_ordinary={
                    m: comparison([float(s[m])-float(o[m]) for o, s in paired]) for m in metrics})


def report(root, group, pilot=False):
    dest = root / (group + ("-pilot" if pilot else ""))
    frozen = (dest/"manifest.json").read_bytes()
    plan = manifest(group, pilot)
    if frozen != encoded(plan):
        raise ValueError("Source, plan or runtime differs from frozen run")
    digest = hashlib.sha256(frozen).hexdigest()

    def read(item):
        i, t = item
        path = dest / f"part-{i%plan['shards']:03d}" / (t["id"]+".json")
        record = json.loads(path.read_text())
        if record["task"] != t or record["manifest"] != digest:
            raise ValueError(f"Checkpoint mismatch: {path}")
        return record

    grouped = defaultdict(list)
    times = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(read, enumerate(plan["tasks"])):
            task = row["task"]
            times.append(row["seconds"])
            grouped[task["dgm"], task["n"], task["h"]].append(row["result"])
    cells = []
    for (dgm, n, h), records in sorted(grouped.items()):
        summary = (summarise_selection(records) if group == "selection"
                   else summarise_tests(records, n, h))
        cells.append(dict(dgm=dgm, n=n, h=h, **summary))
    return dict(group=group, pilot=pilot, digest=digest, records=len(times),
                total_worker_seconds=sum(times), median_seconds=float(np.median(times)), cells=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    result = report(a.root, a.group, a.pilot)
    a.output.write_bytes(encoded(result))
    print(result["group"], result["records"], result["digest"])
