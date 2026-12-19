"""Freeze the pilot choices and run the five-way grouped RAND comparison."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.revision.local_pilots import continuous as c, wide, report
from experiments.revision.local_pilots.common import encoded, seed_for, sha256, write_once

HERE = Path(__file__).parent
VERSION = "applications-frozen-1"
PAIRS = {"rand": ("poisson", "nb2"), "nhanes": ("loglogistic", "inverse_weibull")}
COMPARATORS = {"rand": ("nb2", "nb2"), "nhanes": ("loglogistic", "loglogistic")}


def library(names):
    return [t for k in (1, 2) for t in combinations_with_replacement(names, k)]


def rand_task(root):
    return next(t for t in wide.jobs(root) if t["dataset"] == "rand"
                and t["spec"]["experiment"] == "fullfit" and tuple(t["families"]) == PAIRS["rand"])


def rand_data(root, fold):
    if fold not in range(6):
        raise ValueError(fold)
    spec = rand_task(root)["spec"]
    a, _ = wide.empirical(spec)
    raw = pd.read_csv(spec["raw_path"]).iloc[a["row_indices_train"]].reset_index(drop=True)
    y = a["y_train"]
    np.testing.assert_array_equal(raw.notmdvis, y)
    if len(raw) != 5912 or not raw.zper.is_unique:
        raise ValueError("RAND participant inventory changed")
    cells = raw.groupby(["site", "plan", "income"], dropna=False, sort=True).ngroup().to_numpy()
    units = np.random.default_rng(seed_for(VERSION, "rand-folds")).permutation(np.unique(cells))
    assignment = np.empty(len(y), int)
    for i, block in enumerate(np.array_split(units, 5)):
        assignment[np.isin(cells, block)] = i
    train, test = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
    if np.intersect1d(cells[train], cells[test]).size:
        raise ValueError("Overlapping proxy cells")
    fields = list(dict.fromkeys(col.split("=")[0] for col in wide.RAND))
    x, xt, cols, _ = c.app.prep.train_encode(raw[fields], train, test, ("site",))
    names = ["Intercept", *wide.RAND]
    ids = [list(cols).index(name) for name in names]
    x, xt = x[:, ids], xt[:, ids]
    if fold == 5:
        np.testing.assert_array_equal(x, wide.rand(spec)[0])
    scaler = wide.Standardizer().fit(x)
    x = scaler.transform(x)
    if np.linalg.matrix_rank(x) != len(names):
        raise ValueError("Rank-deficient RAND design")
    held = (scaler.transform(xt), y[test], cells[test]) if test.size else None
    return x, y[train], held, scaler, names, cells[train], assignment


def survey(root):
    frame, y, groups, fold = c.data.source(root, "nhanes")
    x, yd, _, scaler, meta = c.data.prepare(root, "nhanes", 3)
    dev = fold >= 0
    if dev.sum() != 3997 or (~dev).sum() != 1021 or np.intersect1d(groups[dev], groups[~dev]).size:
        raise ValueError("Unexpected survey split")
    median = frame.loc[dev].median()
    raw = np.column_stack((np.ones(len(frame)), frame.fillna(median).to_numpy(float)))
    z = scaler.transform(raw)
    np.testing.assert_allclose(z[dev], x, rtol=0., atol=1e-12)
    np.testing.assert_array_equal(y[dev], yd)
    if not np.isfinite(z).all() or np.linalg.matrix_rank(z[~dev]) != z.shape[1]:
        raise ValueError("Survey rank or preprocessing failure")
    if len(np.unique(groups[~dev])) != 6 or meta["columns"][1:] != list(frame.columns):
        raise ValueError("Survey units or columns changed")
    return z[~dev], y[~dev], groups[~dev], scaler, meta["columns"], fold


def pilot_paths(root):
    for suffix in ("", "_expanded", "_starts", "_expanded_starts"):
        directory = root/(c.SCREEN+suffix)
        for t, r in report.records(directory):
            if t["name"] != "nhanes" or t["fold"] != 3:
                continue
            if len(t["families"]) == 2 and t["starts"] != 32:
                continue
            if r.get("issue") or "ebic" not in r:
                raise ValueError(t["id"])
            yield tuple(t["families"]), directory/(t["id"]+".json")


def rand_jobs(root):
    for f in (5, 0, 1, 2, 3, 4):
        seed = rand_task(root)["seed"] if f == 5 else seed_for(VERSION, "rand", f)
        for pair in library(PAIRS["rand"]):
            yield dict(id=f"rand-{f}-"+"-".join(pair), root=str(root), fold=f, seed=seed,
                       families=list(pair), starts=32)


def freeze(root):
    pilot = dict(pilot_paths(root))
    if set(pilot) != set(library(c.EXPANDED)):
        raise ValueError("Incomplete NHANES leaderboard")
    r = rand_data(root, 5)
    s = survey(root)
    files = [HERE/"APPLICATIONS.md", HERE/"IDENTIFICATION.md", Path(__file__),
             Path(rand_task(root)["spec"]["raw_path"]), *pilot.values(),
             *(root/f for f in c.data.FILES["nhanes"]), Path(c.app.MANIFEST),
             *sorted(Path("src/mixglm").rglob("*.py"))]
    for module in (c, c.data, wide, report, c.app, c.profile, c.ps, c.app.fixed, c.app.pair.sel,
                   c.app.prep):
        files.append(Path(module.__file__))
    config = dict(version=VERSION, targets=PAIRS, comparators=COMPARATORS,
                  rand_jobs=list(rand_jobs(root)),
                  nhanes_fits={"+".join(k): str(p) for k, p in pilot.items()},
                  inference_seeds=dict(rand=rand_task(root)["seed"], nhanes=seed_for(VERSION, "inference")),
                  columns=dict(rand=r[4], nhanes=s[4]),
                  splits={n: sha256(encoded(d[-1].tolist())) for n, d in (("rand",r), ("nhanes",s))},
                  files={str(f): sha256(f.read_bytes()) for f in files})
    write_once(root/VERSION/"freeze.json", encoded(config))
    print("Frozen:", len(pilot), "survey candidates;", len(config["rand_jobs"]), "RAND tasks")


def check(root):
    cfg = json.loads((root/VERSION/"freeze.json").read_bytes())
    for name, digest in cfg["files"].items():
        if sha256(Path(name).read_bytes()) != digest:
            raise ValueError("Frozen file changed: "+name)
    return cfg


def fit_rand(job):
    x, y, held, scaler, names, groups, _ = rand_data(Path(job["root"]), job["fold"])
    comps = c.components(job["families"])
    seed = job["seed"]
    fits = c.app.starts(x, y, comps, seed, job["starts"])
    full = c.app.pair.sel.best(fits, comps)
    out = dict(n=len(y), units=len(np.unique(groups)), condition=np.linalg.cond(x),
               starts=[float(f.loglik) if f is not None else None for f in fits])
    if full is None:
        return dict(out, issue="no converged full fit")
    idx = c.profile._build_index(comps, x.shape[1])
    ids = np.stack([np.arange(b.start+1, b.stop) for b in idx.beta_slices])

    def record(state, key, ll):
        fit = c.app.describe(state, key, comps, scaler, dict(columns=names), held)
        report.check_scores(fit, held, scaler, names)
        df = len(idx.names)-key.count("0")
        mask = (np.array(list(key)) == "1").reshape(ids.shape)
        info = c.ps.geometry(x, y, comps, state, idx, ids, mask)
        if info is not None and abs(info[0].loglik-ll) > 1e-6:
            raise ValueError("RAND likelihood mismatch")
        return dict(fit, ll=ll, df=df, bic=-2*ll+df*np.log(len(y)),
                    issues=info[2] if info is not None else ["unreliable curvature or score"])

    state = c.app.pair.state(full)
    out["full"] = record(state, "1"*ids.size, full.loglik)
    issue = c.profile._recession_issue(x, y, comps[0].family.support.kind)
    if issue:
        return dict(out, issue=issue)
    search = c.search(x, y, comps, state, seed)
    if "issue" in search:
        return dict(out, issue=search["issue"])
    states = search.pop("states")
    out["search"] = search
    key = search["decisions"]["ebic"]
    out["ebic"] = record(states[key], key, search["ll"][key])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=("freeze", "rand"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    base = args.folder/VERSION
    if args.stage == "freeze":
        freeze(args.folder)
    else:
        cfg = check(args.folder)
        c.run(base/"rand", cfg["rand_jobs"], fit_rand, args.workers, [base/"freeze.json", __file__])
