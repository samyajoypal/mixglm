"""Wider, fixed covariate inventories for the two exploratory selection examples."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.revision.local_pilots import applications as app, profile, report
from experiments.revision.local_pilots.common import components, run, task
from experiments.revision.prepare_revision_inputs import empirical, encoded, sha256, write_once
from mixglm.inference.vectorized import _recession_issue
from mixglm.utils.standardize import Standardizer


AMES_URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_DIGEST = "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"
AMES = ("Lot Area", "Lot Frontage", "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
        "Mas Vnr Area", "BsmtFin SF 1", "Total Bsmt SF", "Central Air", "Gr Liv Area", "Full Bath",
        "Half Bath", "Bedroom AbvGr", "Kitchen AbvGr", "TotRms AbvGrd", "Fireplaces", "Garage Cars",
        "Wood Deck SF", "Open Porch SF", "Enclosed Porch", "Screen Porch", "Yr Sold", "Kitchen Qual")
RAND = (*app.RAND, "tookphys", "lpi", "mdeoff", "idp", "hlthg", "hlthf", "hlthp",
        "site=2", "site=3", "site=4", "site=5", "site=6")
MODELS = [("gaussian",), ("student_t",), ("gaussian", "gaussian"), ("student_t", "student_t"),
          ("gaussian", "student_t")]


def ames(path, fold):
    if sha256(Path(path).read_bytes()) != AMES_DIGEST:
        raise ValueError("Ames source changed")
    raw = pd.read_csv(path, sep="\t")
    if not raw.PID.is_unique or raw.PID.isna().any():
        raise ValueError("Group splits by parcel before continuing")
    frame = raw.loc[raw["Yr Sold"] < 2010].copy()
    year = frame["Yr Sold"].to_numpy()
    test = year == fold
    train = year < fold if fold else np.ones(len(frame), bool)
    frame["Central Air"] = frame["Central Air"].map({"Y": 1., "N": 0.})
    frame["Kitchen Qual"] = frame["Kitchen Qual"].map(dict(Po=1, Fa=2, TA=3, Gd=4, Ex=5))
    for col in ("Lot Area", "Gr Liv Area"):
        frame[col] = np.log(frame[col])
    frame["Year Built"] = frame["Yr Sold"]-frame["Year Built"]
    frame["Year Remod/Add"] = frame["Yr Sold"]-frame["Year Remod/Add"]
    names = ["Intercept", *AMES]
    names[1], names[5], names[6], names[11] = "log lot area", "age", "years since remodel", "log living area"
    values = frame.loc[:, list(AMES)]
    z = values.fillna(values.loc[train].median()).to_numpy(float)
    x = np.column_stack((np.ones(len(z)), z))
    y = np.log(frame.SalePrice.to_numpy(float))
    if fold and np.any(train & test):
        raise ValueError("Overlapping years")
    return x[train], y[train], (x[test], y[test], frame.PID.to_numpy()[test]) if fold else None, names


def rand(spec):
    a, _ = empirical(spec)
    names = ["Intercept", *RAND]
    ids = [list(a["feature_names"]).index(name) for name in names]
    held = None
    if spec["experiment"] == "application":
        if np.intersect1d(a["groups_train"], a["groups_test"]).size:
            raise ValueError("Overlapping RAND participants")
        held = a["X_test"][:, ids], a["y_test"], a["groups_test"]
    return a["X_train"][:, ids], a["y_train"], held, names


def inputs(t):
    x, y, held, names = rand(t["spec"]) if t["dataset"] == "rand" else ames(t["path"], t["fold"])
    scaler = Standardizer().fit(x)
    x = scaler.transform(x)
    if not np.all(np.isfinite(x)) or np.linalg.matrix_rank(x) != len(names):
        raise ValueError("Training design is not full rank")
    if held is not None:
        held = (scaler.transform(held[0]), *held[1:])
    return x, y, held, names, scaler


def experiment(t):
    x, y, held, names, scaler = inputs(t)
    comps = components(t["families"])
    data = dict(columns=names, train=len(x), validation=0 if held is None else len(held[1]))
    problem = _recession_issue(x, y, comps[0].family.support.kind)
    if problem:
        return dict(data=data, issue=problem)
    fits = app.starts(x, y, comps, t["seed"], 8)
    full = app.pair.sel.best(fits, comps)
    out = dict(data=data, likelihoods=[f.loglik if f is not None else None for f in fits])
    if full is None:
        return dict(out, issue="no converged full fit")

    def record(state, key):
        result = app.describe(state, key, comps, scaler, data, held)
        report.check_scores(result, held, scaler, names)
        info = app.fixed.vectorized_louis(X=x, y=y, components=comps, information_only=True, **state)
        result["bounds"] = [s for s in info.issues if "boundary" in s or "weight" in s]
        result["ll"] = info.loglik
        df = len(info.theta_hat)-key.count("0")
        result["criterion_bic"] = -2*info.loglik + df*np.log(len(x))
        return result

    state = app.pair.state(full)
    full_mask = "1"*(len(comps)*(x.shape[1]-1))
    out["full"] = record(state, full_mask)
    if len(set(t["families"])) == 2:
        search = profile.search(x, y, comps, state, t["seed"])
        out["search"] = search
        if "issue" in search:
            return dict(out, issue=search["issue"])
        for rule, mask in search["decisions"].items():
            out[rule] = record(search["states"][mask], mask)
            if abs(out[rule]["ll"]-search["ll"][mask]) > 1e-6:
                raise ValueError("Selected refit likelihood mismatch")
    return out


def jobs(folder):
    for fold in (2008, 2009, 0):
        for model in MODELS:
            yield task("wide", f"ames-{fold}-{'-'.join(model)}", dataset="ames", fold=fold,
                       families=list(model), path=str(folder/"AmesHousing.txt"))
    for t in app.jobs(8):
        if t["spec"]["dgm"] == "rand":
            yield dict(t, dataset="rand")


def summarise(folder):
    results = {}
    for t, r in report.records(folder):
        row = dict(data=r["data"], issue=r.get("issue"),
                   converged=sum(v is not None for v in r.get("likelihoods", [])))
        for key in ("full", "bic", "ebic"):
            if key not in r:
                continue
            fit = r[key]
            row[key] = dict(loglik=fit["ll"], bic=fit["criterion_bic"], scores=fit["scores"],
                            weights=[c["weight"] for c in fit["components"]], bounds=fit["bounds"],
                            active=[c["active"] for c in fit["components"]])
        results[t["id"]] = row
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    folder = args.folder/"wide"
    run(folder, list(jobs(args.folder)), experiment, args.workers,
        [__file__, profile.__file__, app.__file__, report.__file__, app.MANIFEST])
    write_once(args.output, encoded(summarise(folder)))
