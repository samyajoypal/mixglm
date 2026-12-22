"""Cross-validate the four-predictor RAND model, timing only the optimisation."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from time import process_time, perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.revision.applications.rand_data import FEATURES, population
from experiments.revision.applications.frozen_applications import VERSION, seed_for
from experiments.revision.prepare_revision_inputs import encoded, sha256, write_once
from reproduction.applications import RAND
from reproduction.rand.fit import assess, fit_pem
from reproduction.rand.inputs import WORK
from reproduction.rand.model import RandModel

BASE = WORK / "matched_cv"
R_SCRIPT = Path(__file__).with_name("time_cv.R")


def data(i):
    path = Path("scratch/revision_raw_20261026/randhealth.csv")
    _, y, ix, _ = population(path, RAND)
    raw = pd.read_csv(path).iloc[ix].reset_index(drop=True)
    cells = raw.groupby(["site", "plan", "income"], sort=True, dropna=False).ngroup().to_numpy()
    units = np.random.default_rng(seed_for(VERSION, "rand-folds")).permutation(np.unique(cells))
    assert len(units) == 1806
    test = np.isin(cells, np.array_split(units, 5)[i])
    assert test.sum() == [1202, 1242, 1174, 1123, 1171][i]
    x = raw[list(FEATURES)].to_numpy(float)
    x = np.where(np.isfinite(x), x, np.nanmedian(x[~test], axis=0))
    sd = x[~test].std(axis=0)
    z = (x - x[~test].mean(axis=0)) / sd
    x = np.column_stack([np.ones(len(y)), z])
    train = RandModel(x[~test], y[~test], sd[0])
    held = RandModel(x[test], y[test], sd[0])
    return train, held, sha256(encoded(np.flatnonzero(test).tolist()))


def score(m, t):
    nb, po, a, b = m.parts(t)
    mu = expit(t[0]) * np.exp(a) + expit(-t[0]) * np.exp(b)
    return dict(log_sum=float(np.logaddexp(nb, po).sum()), sse=float(np.sum((m.y - mu)**2)))


def run(i):
    m, held, split = data(i)
    folder = BASE / str(i)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    csv = folder / "train.csv"
    if not csv.exists():
        np.savetxt(csv, np.column_stack([m.y, m.x[:, 1:]]), delimiter=",",
                   header="y,age,female,coins,education", comments="", fmt="%.17g")
    np.testing.assert_array_equal(np.loadtxt(csv, delimiter=",", skiprows=1),
                                  np.column_stack([m.y, m.x[:, 1:]]))
    write_once(folder / "task.json", encoded(dict(split=split, script=sha256(R_SCRIPT.read_bytes()),
                                               input=sha256(csv.read_bytes()), seed=1801+i)))
    if not (folder / "fitted.json").exists():
        subprocess.run(["Rscript", "--vanilla", str(R_SCRIPT), str(folder), str(i)], check=True)
    r = json.loads((folder / "fitted.json").read_bytes())
    t = np.array(r["initial"])
    diff = np.max(np.abs(m.posterior(t) - np.fromfile(folder / "initial.bin", dtype=float)))
    assert diff < 1.1e-10 and r["seed"] == 1801+i
    if not (folder / "mixglm.json").exists():
        state = m.state(t)
        start, wall = process_time(), perf_counter()
        fit = fit_pem(y=m.y, X=m.x, components=m.components, initial_state=state,
                      n_starts=1, max_iter=1000, tol=1e-10, stationarity_tol=1e-5,
                      joint_polish=True, polish_after=25, polish_max_iter=1000)
        cpu, elapsed = process_time()-start, perf_counter()-wall
        result = dict(theta=m.pack(fit).tolist(), ll=float(fit.loglik), cpu_seconds=cpu,
                      elapsed=elapsed, converged=bool(fit.converged), iterations=int(fit.n_iter))
        write_once(folder / "mixglm.json", encoded(result))
    py = json.loads((folder / "mixglm.json").read_bytes())
    row = dict(fold=i+1, n=len(held.y), seed=r["seed"], split=split, initial_error=float(diff))
    for label, saved in [("mixglm", py), ("gamlss", r)]:
        check = assess(m, np.array(saved["theta"]), saved["ll"])
        rec = {key: saved[key] for key in ["cpu_seconds", "elapsed", "converged", "iterations"]}
        rec.update({key: check[key] for key in ["common_loglik", "score_inf_per_obs",
                                                "stationary", "residual"]})
        if saved["converged"] and check["stationary"]:
            rec.update(score(held, np.array(saved["theta"])))
        row[label] = rec
    print(i+1, row, flush=True)
    return row


if __name__ == "__main__":
    os.umask(0o077)
    for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[var] = "1"
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(run, range(5)))
    report = dict(folds=rows)
    n = sum(row["n"] for row in rows)
    assert n == 5912
    for name in ("mixglm", "gamlss"):
        values = [row[name] for row in rows]
        if all("sse" in a for a in values):
            report[name] = dict(log_score=sum(a["log_sum"] for a in values)/n,
                                rmse=float(np.sqrt(sum(a["sse"] for a in values)/n)),
                                median_cpu_seconds=float(np.median([a["cpu_seconds"] for a in values])))
            print(name, report[name])
    write_once(BASE / "summary.json", encoded(report))
