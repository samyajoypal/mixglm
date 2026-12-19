"""Matched single-start software benchmark under the three scalar null designs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.revision.inference_study import fixed as f
from experiments.revision.prepare_revision_inputs import seed_for, encoded, sha256, write_once
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.inference.louis import _unpack_theta

R = Path(__file__).with_suffix(".R")
N = 500
TEST = 1000


def dataset(name, seed, n):
    return f.generate(name, n, 0, seed)


def prepare(base, pilot):
    rows = []
    for i in range(2 if pilot else 50):
        for j, name in enumerate(f.NAMES):
            label = f"{name}-{i:03d}"
            key = "mixglm-software-pilot" if pilot else "mixglm-software-1"
            task = dict(name=name, seed=seed_for(key, label, "train"),
                        test_seed=seed_for(key, label, "test"),
                        r_seed=(50001 if pilot else 60001)+i*3+j, script=sha256(R.read_bytes()))
            x, y, *_ = dataset(name, task["seed"], N)
            folder = base / label
            write_once(folder/"task.json", encoded(task))
            file = folder/"train.csv"
            if not file.exists():
                np.savetxt(file, np.column_stack([y, x[:, 1:]]), delimiter=",",
                           header="y,x1,x2,x3,x4", comments="", fmt="%.17g")
            np.testing.assert_array_equal(np.loadtxt(file, delimiter=",", skiprows=1),
                                          np.column_stack([y, x[:, 1:]]))
            rows.append(folder)
    return rows


def r_batch(folders):
    if folders:
        subprocess.run(["Rscript", "--vanilla", str(R), *map(str, folders)], check=True)


def state(theta, comps, p=5):
    pi, betas, extras = _unpack_theta(np.asarray(theta), components=comps, idx=f._build_index(comps, p))
    return dict(pi=pi, betas=betas, extras=extras)


def assess(x, y, comps, scaler, params, ll, converged, cpu, test):
    res = f.vectorized_louis(X=x, y=y, components=comps, **params, min_pi=f.FLOOR)
    np.testing.assert_allclose(res.loglik, ll, atol=1e-4, rtol=0.)
    row = dict(ll=res.loglik, cpu=cpu, native=bool(converged), residual=res.stationarity,
               passed=bool(converged and res.stationarity <= 1e-5), issues=list(res.issues))
    if row["passed"]:
        xt, yt, _, sc, _ = test
        xt = scaler.transform(xt * sc.scale_ + sc.mean_)
        _, ll_test = compute_responsibilities(y=yt, X=xt, components=comps, **params)
        row["log_score"] = float(ll_test/TEST)
        if not res.issues and not res.restrictions:
            transform, c = f.coordinates(comps, scaler)
            wald = f.linear_wald(f._change_coordinates(res, transform), c.sum(axis=0))
            row["se"] = float(wald.se[0])
    return row


def compare(folder):
    task = json.loads((folder/"task.json").read_bytes())
    name = task["name"]
    r = json.loads((folder/"R.json").read_bytes())
    row = dict(id=folder.name, name=name, r_native=r.get("converged",False))
    if not r.get("initial"):
        return dict(row, start_error=r.get("error", "no start"))
    x, y, comps, scaler, _ = dataset(name, task["seed"], N)
    test = dataset(name, task["test_seed"], TEST)
    init = state(r["initial"], comps)
    if name == "gaussian_t" and not np.log(1e-8) <= init["extras"][1]["log_nu_m2"] <= np.log(1e6):
        return dict(row, start_error="Student degrees of freedom outside shared range")
    weights, _ = compute_responsibilities(y=y, X=x, components=comps, **init)
    err = np.max(abs(weights[:,0] - np.fromfile(folder/"initial.bin", dtype=float)))
    if err > 1e-8:
        raise ValueError(f"{folder}: initial posterior mismatch {err:g}")
    row["initial_error"] = float(err)
    if "theta" in r:
        row["vcov"] = r.get("vcov")
        try:
            row["gamlss"] = assess(x,y,comps,scaler,state(r["theta"],comps),
                                   r["ll"],r["converged"],r["cpu"],test)
        except (ValueError, FloatingPointError) as exc:
            row["gamlss_error"] = str(exc)
    else:
        row["gamlss_error"] = r["error"]
    file = folder/"mixglm.json"
    if not file.exists():
        t = process_time()
        try:
            fit = f.fit_one(x,y,comps,task["seed"],0,warm=init)
            cpu = process_time()-t
            mc = dict(cpu=cpu, converged=bool(fit.converged), ll=float(fit.loglik),
                      pi=fit.pi.tolist(), betas=[b.tolist() for b in fit.betas], extras=fit.extras)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            mc = dict(error=str(exc))
        write_once(file, encoded(mc))
    mc = json.loads(file.read_bytes())
    if "error" in mc:
        row["mixglm_error"] = mc["error"]
    else:
        params = {k:np.asarray(mc[k]) for k in ("pi","betas")}
        row["mixglm"] = assess(x,y,comps,scaler,dict(params,extras=mc["extras"]),
                              mc["ll"],mc["converged"],mc["cpu"],test)
    return row


def summarise(rows):
    results = {}
    for name in f.NAMES:
        study = [row for row in rows if row["name"]==name]
        pair = [row for row in study if all(row.get(m,{}).get("passed") for m in ("mixglm","gamlss"))]
        stats = {"planned":len(study), "paired":len(pair),
                 "shared_start":sum("initial_error" in r for r in study),
                 "r_native_all":sum(r["r_native"] for r in study)}
        for m in ("mixglm","gamlss"):
            vals = [row.get(m,{}) for row in study]
            stats[m] = dict(native=sum(bool(x.get("native")) for x in vals),
                            passed=sum(bool(x.get("passed")) for x in vals),
                            eligible=sum("se" in x for x in vals))
            if pair:
                stats[m].update(median_cpu=float(np.median([r[m]["cpu"] for r in pair])),
                                log_score=float(np.mean([r[m]["log_score"] for r in pair])))
        if pair:
            ratios = [r["gamlss"]["cpu"]/r["mixglm"]["cpu"] for r in pair]
            stats.update(median_ratio=float(np.median(ratios)), faster=sum(v>1 for v in ratios))
            for key in ["ll","log_score"]:
                changes = np.array([r["mixglm"][key]-r["gamlss"][key] for r in pair])
                stats[key] = dict(mean=float(changes.mean()), median=float(np.median(changes)),
                                  mcse=float(changes.std(ddof=1)/np.sqrt(len(pair))) if len(pair)>1 else None)
        results[name] = stats
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    base = Path("scratch/software_pairs") / ("pilot" if args.pilot else "study")
    os.umask(0o077)
    for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[var] = "1"
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=args.workers) as pool:
        folders = prepare(base,args.pilot)
        todo = [folder for folder in folders if not (folder/"R.json").exists()]
        list(pool.map(r_batch, [todo[j::args.workers] for j in range(args.workers)]))
        rows = list(pool.map(compare,folders))
    stats = summarise(rows)
    print(json.dumps(stats))
    write_once(base/"summary.json",encoded(dict(results=stats,rows=rows)))
