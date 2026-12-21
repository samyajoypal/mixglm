"""Cross the paper's designs with sample size and local effect, fitting full regressions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import subprocess
from time import process_time

import numpy as np
from experiments.revision.inference_study import balanced_design as bd
from experiments.revision.inference_study.fixed import NAMES, generate, fit_one
from experiments.revision.prepare_revision_inputs import seed_for, encoded, write_once
from reproduction.software.simulation import TEST, state, assess, compute_responsibilities

ROOT = Path("scratch/software_pairs/grid")
DESIGN = json.loads(Path(bd.__file__).with_suffix(".json").read_bytes())["design"]
R_SCRIPT = Path(__file__).with_suffix(".R")


def cells():
    for name in NAMES:
        size = 2 if name=="gamma_lognormal" else 4
        for n in (200, 500, 1000):
            for h in (-2*size, -size, 0, size, 2*size):
                yield name, "fixed", n, h
        for n in (500, 1000):
            for variant in ("original", "balanced"):
                yield name, variant, n, 0
        yield name, "null_second", 1000, 0
    yield "poisson_nb2", "retrospective", 1500, 0


def dataset(cfg, test=False):
    name, design = cfg["name"], cfg["design"]
    n, seed = (TEST,cfg["test_seed"]) if test else (cfg["n"],cfg["seed"])
    if design in ("fixed","retrospective","original"):
        # The test set is generated under the training alternative, h/sqrt(n_train).
        h = cfg["h"] * np.sqrt(n/cfg["n"])
        return generate(name,n,h,seed,support=design=="original")[:4]
    beta = np.array(DESIGN[name]["beta"])
    if design=="null_second":
        beta[1,1:] = 0.
    x,y,comps,_,_ = bd.draw(name,n,seed,beta)
    sc = bd.Standardizer().fit(x)
    return sc.transform(x),y,comps,sc


def prepare(i, rep, pilot):
    name,design,n,h = list(cells())[i]
    key = "mixglm-grid-check" if pilot else "mixglm-grid-1"
    label = f"{i:02d}-{rep:02d}"
    folder = ROOT/("pilot" if pilot else "study")/label
    cfg = dict(grid=True, id=label, name=name, design=design, n=n, h=h,
               seed=seed_for(key,label,"train"), test_seed=seed_for(key,label,"test"),
               r_seed=(200000 if pilot else 300000)+1000*i+rep*10)
    write_once(folder/"task.json",encoded(cfg))
    x,y,_,_ = dataset(cfg)
    header = ",".join(["y"]+[f"x{k}" for k in range(1,x.shape[1])])
    csv = folder/"train.csv"
    a = np.column_stack((y,x[:,1:]))
    if not csv.exists():
        np.savetxt(csv,a,delimiter=",",comments="",header=header,fmt="%.17g")
    np.testing.assert_array_equal(np.loadtxt(csv,delimiter=",",skiprows=1),a)
    return folder


def fit_python(folder, cfg, x, y, comps, init):
    file = folder/"mixglm.json"
    if not file.exists():
        try:
            t = process_time()
            fit = fit_one(x,y,comps,cfg["seed"],0,warm=init)
            saved = dict(cpu=process_time()-t, converged=bool(fit.converged),
                         ll=float(fit.loglik),pi=fit.pi.tolist(),
                         betas=[v.tolist() for v in fit.betas],extras=fit.extras)
        except (FloatingPointError,ValueError,RuntimeError,OverflowError,np.linalg.LinAlgError) as exc:
            saved = dict(error=str(exc))
        write_once(file,encoded(saved))
    return file


def compare(folder):
    cfg = json.loads((folder/"task.json").read_bytes())
    row = {**cfg}
    r = json.loads((folder/"R.json").read_bytes())
    row["attempts"] = r["attempt"]
    if not (folder/"initial.bin").exists():
        row["start_error"] = r.get("error","missing start")
        return row
    x,y,comps,sc = dataset(cfg)
    test = (*dataset(cfg,True),None)
    init = state(r["initial"],comps,x.shape[1])
    post,_ = compute_responsibilities(y=y,X=x,components=comps,**init)
    row["initial_error"] = float(np.max(np.abs(post[:,0]-np.fromfile(folder/"initial.bin"))))
    if not row["initial_error"]<1e-8:
        row["start_error"] = "incompatible initial weights"
        return row
    file = fit_python(folder, cfg, x, y, comps, init)
    for label,file in [("mixglm",file),("gamlss",folder/"R.json"),("gamlss2",folder/"rs.json")]:
        v = json.loads(file.read_bytes())
        if v.get("error"):
            row[label] = dict(error=v["error"])
            continue
        if label=="gamlss2":
            row["rs_initial_error"] = v["initial_error"]
        try:
            p = (state(v["theta"],comps,x.shape[1]) if label!="mixglm" else
                 dict(pi=np.asarray(v["pi"]),betas=np.asarray(v["betas"]),extras=v["extras"]))
            row[label] = assess(x,y,comps,sc,p,v["ll"],v["converged"],v["cpu"],test)
        except (AssertionError,FloatingPointError,ValueError,RuntimeError,OverflowError,np.linalg.LinAlgError) as exc:
            row[label] = dict(error=str(exc))
    return row


def batch(labels):
    todo = [prepare(*t) for t in labels]
    pending = [p for p in todo if not (p/"result.json").exists()]
    if pending:
        subprocess.run(["Rscript","--vanilla",str(R_SCRIPT),*map(str,pending)],check=True)
    for p in pending:
        write_once(p/"result.json",encoded(compare(p)))


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    plan = [(i,j,args.pilot) for j in range(1 if args.pilot else 10)
            for i,_ in enumerate(cells()) if not args.pilot or i in (0,15,20,36,40,58)]
    np.random.default_rng(12801).shuffle(plan)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(batch,[plan[i:i+7] for i in range(0,len(plan),7)]))
    rows = [json.loads((ROOT/("pilot" if p else "study")/f"{i:02d}-{j:02d}"/"result.json").read_bytes())
            for i,j,p in sorted(plan)]
    write_once(ROOT/("pilot" if args.pilot else "study")/"summary.json",encoded(rows))
