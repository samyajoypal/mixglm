"""Audit an entire one-core job before using any within-sample CPU ratios."""
from pathlib import Path
import argparse
import json

import numpy as np

from reproduction.software import report


def check_binding(folder):
    meta = report.read(folder/"python.json")
    r = report.read(folder/"R.json")
    if (r["node"] != meta["node"] or r["cpu"] != str(meta["cpu"]) or
            meta["cpu"] != meta["allocated_cpu"] or not meta["job"]):
        raise ValueError("Python and R have different CPU bindings")
    if any(v["num_threads"]!=1 for v in meta["pools"]):
        raise ValueError("Multiple threads")
    return meta


def checked(folder):
    meta = check_binding(folder)
    rows = report.read(folder/"summary.json")
    report.validate(rows)
    expected = {f"{i:02d}-{j:02d}" for i in range(61) for j in range(10)}
    if {a["id"] for a in rows}!=expected:
        raise ValueError("Incomplete simulation grid")
    for a in rows:
        if a["cpu_id"]!=meta["cpu"]:
            raise ValueError("CPU changed")
        if "start_error" in a:
            if a["order"]:
                raise ValueError("Fit attempted despite an invalid start")
            continue
        required = [*report.PROGRAMS,"flex"]
        if a["name"]=="poisson_nb2":
            required.append("count")
        if sorted(a["order"])!=sorted(required):
            raise ValueError("Missing or repeated program")
        for key in required:
            v = a[key]
            if not report.passed(a,key):
                continue
            if (not v["native"] or not v["residual"] <= 1e-5 or
                    not np.isfinite([v["log_score"],v["ll"],v["cpu"]]).all() or
                    v["cpu"]<=0 or not a["initial_error"]<1e-8):
                raise ValueError("Invalid fit")
            if key in ("count","flex") and not v["initial_error"]<1e-8:
                raise ValueError("Different initial memberships")
    return rows


def rand_comparisons(folder, rand):
    meta = check_binding(folder)
    other = report.read(rand/"python.json")
    for k in ("node","job","cpu","allocated_cpu","physical_package_id","core_id","model"):
        if other[k]!=meta[k]:
            raise ValueError("Different RAND allocation")
    folds = report.read(rand/"summary.json")["folds"]
    if ([a["fold"] for a in folds]!=[1,2,3,4,5] or
            [a["n"] for a in folds]!=[1202,1242,1174,1123,1171] or
            len({a["split"] for a in folds})!=5):
        raise ValueError("Missing or repeated RAND fold")
    out = {}
    for key in ("gamlss","gamlss2","count","flex"):
        ok = []
        for row in folds:
            if row["cpu_id"]!=meta["cpu"] or not row["initial_error"]<1.1e-10:
                raise ValueError("Invalid RAND binding or start")
            fits = [row["mixglm"],row[key]]
            if not all(v.get("stationary") and v.get("converged") for v in fits):
                continue
            if any(not v.get("initial_error",0)<1e-8 or not v["cpu_seconds"]>0 for v in fits):
                raise ValueError("RAND start or timing failure")
            ok.append(row)
        out[key] = dict(paired=len(ok))
        if ok:
            times = np.array([[a[k]["cpu_seconds"] for k in ("mixglm",key)] for a in ok])
            out[key].update(seconds=np.median(times,axis=0).tolist(),
                            ratio=float(np.median(times[:,1]/times[:,0])))
            if len(ok)==5:
                out[key]["log_score"] = [sum(a[k]["log_sum"] for a in ok)/5912
                                         for k in ("mixglm",key)]
    return out


def pair(rows,key):
    subset = [a for a in rows if key!="count" or a["name"]=="poisson_nb2"]
    ok = [a for a in subset if report.passed(a,key) and report.passed(a,"mixglm")]
    stats = dict(planned=len(subset),paired=len(ok),
                 accepted={k:sum(report.passed(a,k) for a in subset) for k in ("mixglm",key)})
    if not ok:
        return stats
    times, ll, scores = [np.array([[a[k][measure] for k in ("mixglm",key)] for a in ok])
                         for measure in ("cpu","ll","log_score")]
    ratios = times[:,1]/times[:,0]
    tied = abs(ll[:,1]-ll[:,0])<=1e-4
    differences = scores[:,0] - scores[:,1]
    return dict(**stats,seconds=np.median(times,axis=0).tolist(),
                median_ratio=float(np.median(ratios)),faster=int((ratios>1).sum()),
                higher=int((ll[:,0]-ll[:,1]>1e-4).sum()),equal=int(tied.sum()),
                lower=int((ll[:,0]-ll[:,1]< -1e-4).sum()),
                ratio_tied=float(np.median(ratios[tied])) if tied.any() else None,
                mean_log=scores.mean(axis=0).tolist(), delta=float(differences.mean()),
                mcse=float(differences.std(ddof=1)/np.sqrt(len(ok))) if len(ok)>1 else None)


def posterior_ok(result):
    return (result["max_rhat"] <= 1.01 and result["min_ess"] >= 400
            and result["divergences"] == result["treedepth"] == 0)


def prediction(rows, folder, key):
    groups = {}
    for cell in (7,27,47):
        values = [r for r in rows if int(r["id"].split("-")[0])==cell]
        outcomes = []
        eligible = 0
        for row in values:
            path = folder/"study"/row["id"]
            task = report.read(path/"task.json")
            if any(task[k]!=row[k] for k in ("id","seed","test_seed","name","n","h","design")):
                raise ValueError("Different sample or model")
            outcome = report.read(path/f"{key}.json")
            if key=="brms" and outcome["passed"] != posterior_ok(outcome):
                raise ValueError("Inconsistent posterior diagnostics")
            if not outcome["passed"]:
                continue
            if key=="md" and outcome["epochs"]!=500:
                raise ValueError("Pilot score")
            eligible += 1
            if report.passed(row,"mixglm"):
                outcomes.append([row["mixglm"]["log_score"],outcome["score"]])
        groups[values[0]["name"]] = dict(planned=len(values),eligible=eligible,paired=len(outcomes),
            mean_log=np.mean(outcomes,axis=0).tolist() if outcomes else None)
    return groups


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--brms",type=Path)
    p.add_argument("--md",type=Path)
    p.add_argument("--rand",type=Path)
    args = p.parse_args()
    rows = checked(args.folder)
    result = {k:pair(rows,k) for k in ("gamlss","gamlss2","count","flex")}
    result["three_way"] = report.stats(rows)
    if args.rand:
        result["rand"] = rand_comparisons(args.folder,args.rand)
    for k in ("md","brms"):
        path = getattr(args,k)
        if path:
            result[k] = prediction(rows,path,k)
    print(json.dumps(result,allow_nan=False,indent=2))
