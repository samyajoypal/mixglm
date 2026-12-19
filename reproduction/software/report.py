"""Audit the matched software experiments and rebuild the comparison rows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

OUT = Path("reproduction/aggregates/software")
ROOT = Path("scratch/software_pairs")
PROGRAMS = ("mixglm","gamlss","gamlss2")
DESIGNS = ("fixed","original","balanced","null_second","retrospective")


def read(path):
    return json.loads(path.read_bytes())


def passed(row, key):
    return row.get(key,{}).get("passed",False)


def stats(rows):
    complete = [a for a in rows if all(passed(a,k) for k in PROGRAMS)]
    result = dict(N=len(rows), initial=sum("start_error" not in a for a in rows),
                  success=[sum(passed(a,k) for a in rows) for k in PROGRAMS], paired=len(complete))
    if not complete:
        return result
    times, ll, scores = [np.array([[a[k][measure] for k in PROGRAMS] for a in complete])
                         for measure in ("cpu","ll","log_score")]
    assert np.min(times)>0 and np.isfinite(scores).all() and np.isfinite(ll).all()
    dll = ll[:,:1]-ll[:,1:]
    ds = scores[:,:1]-scores[:,1:]
    return dict(**result, seconds=np.median(times,axis=0).tolist(),
                faster=np.sum(times[:,1:]>times[:,:1],axis=0).tolist(),
                ratio=np.median(times[:,1:]/times[:,:1],axis=0).tolist(),
                higher=(dll>1e-4).sum(axis=0).tolist(), lower=(dll< -1e-4).sum(axis=0).tolist(),
                mean_log=scores.mean(axis=0).tolist(), delta=ds.mean(axis=0).tolist(),
                mcse=(ds.std(axis=0,ddof=1)/np.sqrt(len(ds))).tolist() if len(ds)>1 else None)


def group(rows, by_cell=False):
    groups = defaultdict(list)
    for r in rows:
        key = (r["design"],r["name"])
        if by_cell:
            key += (r["n"],r["h"])
        groups[key].append(r)
    return [(k,stats(v)) for k,v in sorted(groups.items(),key=lambda z:(DESIGNS.index(z[0][0]),
            ["gaussian_t","gamma_lognormal","poisson_nb2"].index(z[0][1]),*z[0][2:]))]


def check_external():
    from reproduction.software import simulation as sim
    root = ROOT/"study"
    rows = read(root/"summary.json")["rows"]
    ref = {o["id"]:o for o in read(root/"external.json")}
    assert len(rows)==len({r["id"] for r in rows})==150
    assert set(ref)=={r["id"] for r in rows if passed(r,"mixglm") and passed(r,"gamlss")}
    for row in rows:
        row.pop("vcov",None)  # Not an input to any fit or reported SE.
        folder = root/row["id"]
        cfg = read(folder/"task.json")
        if "initial_error" not in row:
            continue
        x,y,c,s,_ = sim.dataset(cfg["name"],cfg["seed"],sim.N)
        r = read(folder/"rs.json")
        test = sim.dataset(cfg["name"],cfg["test_seed"],sim.TEST)
        row["gamlss2"] = sim.assess(x,y,c,s,sim.state(r["theta"],c),r["ll"],
                                     r["converged"],r["cpu"],test)
        if row["id"] in ref:
            a,contrast = sim.f.coordinates(c,s)
            d = contrast.sum(axis=0)@a
            v = np.asarray(ref[row["id"]]["covariance"])
            row["numerical"] = float(np.sqrt(d@v@d))
            np.testing.assert_allclose(row["numerical"],row["gamlss"]["se"],atol=2e-6,rtol=0.)
    return rows


def check_rand():
    from inputs import WORK, inputs
    from model import RandModel
    from fit import assess
    from matched_cv import data, score
    from mixglm.inference import vectorized_louis
    from mixglm.families._count_numerics import nb2_loglink_derivatives
    x,y,meta = inputs()
    sd = meta["scale_ddof0"][0]
    m = RandModel(x,y,sd)
    starts = []
    for seed in range(1801,1806):
        r = read(WORK/f"{seed}-rs.json")
        check = assess(m,np.asarray(r["theta"]),r["ll"])
        starts.append(dict(**r,seed=seed,stationary=check["stationary"]))
    good = [v for v in starts if v["stationary"] and v["converged"]]
    best = max(good,key=lambda r:r["ll"])
    # Keep a new run independent of the archived reference estimates.
    models = [read(WORK/"fits.json")["selected"]["mixglm"],
              read(WORK/"extended.json")["selected"],best]
    cov = read(WORK/"R_check.json")["native"]
    full = {}
    for key,fit in zip(PROGRAMS,models):
        t = np.asarray(fit["theta"])
        info = vectorized_louis(y=y,X=x,components=m.components,**m.state(t))
        np.testing.assert_allclose(info.loglik,fit.get("ll",fit.get("loglik")),atol=1e-6,rtol=0.)
        H = m.vectorised(t)
        np.testing.assert_allclose(H,info.info,atol=1e-8)
        z = m.posterior(t)
        nb,po,a,b = m.parts(t)
        g,_,u,_,_ = nb2_loglink_derivatives(y,np.exp(a),np.exp(t[6]))
        d = np.column_stack((np.ones(len(y)),g[:,None]*x,u,(np.exp(b)-y)[:,None]*x))
        C = H+d.T@((z*(1-z))[:,None]*d)
        se = lambda mat: float(np.sqrt(m.age@np.linalg.solve(mat,m.age)))
        independent = (np.sqrt(best["age_var"])*10/sd if key=="gamlss2" else
                       cov["mixglm" if key=="mixglm" else "extended_R"]["se_numerical"])
        full[key] = dict(seed=fit["seed"],ll=info.loglik,bic=len(t)*np.log(len(y))-2*info.loglik,
                         estimate=m.age@t,se=se(H),fixed=se(C),reference=independent)
    folds = read(WORK/"matched_cv"/"summary.json")["folds"]
    for i,fold in enumerate(folds):
        train,test,split = data(i)
        assert fold["split"]==split and fold["n"]==len(test.y)
        r = read(WORK/"matched_cv"/str(i)/"rs.json")
        t = np.asarray(r["theta"])
        check = assess(train,t,r["ll"])
        rec = dict(cpu_seconds=r["cpu"],converged=r["converged"],iterations=r["iterations"],
                   stationary=check["stationary"],residual=check["residual"])
        if rec["converged"] and rec["stationary"]:
            rec.update(score(test,t))
        fold["gamlss2"] = rec
    return dict(full=full, valid=len(good),folds=folds)


def rand_stats(r):
    n = sum(v["n"] for v in r["folds"])
    assert n==5912 and len(r["folds"])==5
    results = {}
    for key in PROGRAMS:
        folds = [v[key] for v in r["folds"]]
        if all("sse" in a for a in folds):
            results[key] = dict(**r["full"][key],rmse=np.sqrt(sum(a["sse"] for a in folds)/n),
                log_score=sum(a["log_sum"] for a in folds)/n,
                cpu=np.median([a["cpu_seconds"] for a in folds]))
        else:
            results[key] = dict(**r["full"][key], valid=sum("sse" in a for a in folds))
    return results


def external_stats(rows):
    if len(rows) != 150 or len({r["id"] for r in rows}) != 150:
        raise ValueError("Incomplete independent information check")
    errors = []
    for r in rows:
        eligible = passed(r, "mixglm") and passed(r, "gamlss")
        if eligible != ("numerical" in r):
            raise ValueError(f"Inconsistent Hessian check for {r['id']}")
        if eligible:
            errors.append(abs(r["numerical"] - r["gamlss"]["se"]))
    if not errors or not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite standard errors")
    return dict(planned=len(rows), matched=len(errors), max_abs_error=max(errors))


def validate(rows):
    assert len(rows)==610 and len({r["id"] for r in rows})==610
    assert len({r[k] for r in rows for k in ("seed","test_seed")})==1220
    cells = group(rows,True)
    assert len(cells)==61 and all(r["N"]==10 for _,r in cells)
    for r in rows:
        for p in PROGRAMS:
            if passed(r,p):
                assert r[p]["native"] and r[p]["residual"]<=1e-5 and r["initial_error"]<1e-8
                if p=="gamlss2":
                    assert r["rs_initial_error"]<1e-8


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",choices=("grid","rand","external"))
    args = parser.parse_args()
    if args.freeze:
        if args.freeze=="grid":
            out = read(ROOT/"grid"/"study"/"summary.json")
            validate(out)
        else:
            out = check_rand() if args.freeze=="rand" else check_external()
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/(args.freeze+".json")).write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")
    else:
        grid = read(OUT/"grid.json")
        validate(grid)
        for k,r in group(grid):
            print(k,r)
        print("All",stats(grid))
        print("Independent standard errors",external_stats(read(OUT/"external.json")))
        print("RAND",rand_stats(read(OUT/"rand.json")))
