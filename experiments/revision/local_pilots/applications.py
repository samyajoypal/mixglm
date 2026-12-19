"""Exploratory profile selection using the historical participant splits. No model-based tests."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from experiments.revision import design_basis, prepare_revision_inputs as prep
from experiments.revision.inference_study import fixed, paired_selection as pair
from experiments.revision.local_pilots import profile
from experiments.revision.local_pilots.common import components, run, task
from mixglm.em.responsibilities import log_component_terms
from mixglm.inference.vectorized import _recession_issue
from mixglm.utils.standardize import Standardizer


MANIFEST = Path("reproducibility/20261117/records/production/manifest.json")
RAW = Path("scratch/revision_raw_20261026")
# Covariate blocks, not response-screened slopes. Avoid sparse plan/year indicators,
# duplicate transformations, interactions and administrative time fields.
RAND = ("xage", "female", "coins", "educdec", "black", "income", "child",
        "lfam", "mhi", "disea", "physlm", "ghindx")
MODELS = {
    "rand": [("poisson", "nb2"), ("nb2",), ("nb2", "nb2")],
    "parkinsons": [("gaussian", "gaussian", "student_t"), ("gaussian", "student_t"),
                   ("gaussian",), ("student_t",), ("gaussian",)*3],
}


def jobs(starts):
    manifest = json.loads(MANIFEST.read_bytes())
    for item in manifest["tasks"]["production"]:
        if item["experiment"] not in ("application", "fullfit"):
            continue
        name = item["dgm"]
        source = manifest["sources"][name]
        spec = dict(dgm=name, experiment=item["experiment"], data_seed=item["data_seed"],
                    raw_path=str(RAW/Path(source["path"]).name), raw_sha256=source["sha256"])
        for families in MODELS[name]:
            yield task("application", item["id"]+"-"+"-".join(families), spec=spec,
                       families=list(families), starts=starts, select=len(set(families)) > 1)


def prepare(spec):
    a, meta = prep.empirical(spec)
    test = spec["experiment"] == "application"
    if test and np.intersect1d(a["groups_train"], a["groups_test"]).size:
        raise ValueError("Participant leakage")
    names = list(a["feature_names"])
    cols = [names.index(k) for k in ("Intercept", *RAND)] if spec["dgm"] == "rand" else list(range(len(names)))
    raw = a["X_train"][:, cols]
    basis = design_basis.fit_design_basis(raw, [names[i] for i in cols], scope="training")
    x = basis.transform(raw)
    if x.shape[1] != len(cols):
        raise ValueError("Pilot covariate set changed rank")
    scaler = Standardizer().fit(x)
    names = list(basis.retained_names)
    out = dict(role=meta["evaluation_role"], response=meta["response"], columns=names,
               train_rows=len(x), train_people=len(np.unique(a["groups_train"])),
               test_rows=len(a["y_test"]) if test else 0,
               test_people=len(np.unique(a["groups_test"])) if test else 0)
    if spec["dgm"] == "rand":
        train = a["X_train"]
        old = design_basis.fit_design_basis(train, a["feature_names"], scope="training").transform(train)
        out["legacy_check"] = dict(columns=train.shape[1], rank=old.shape[1],
                                   issue=_recession_issue(old, a["y_train"], "nonnegative_int"))
    x = scaler.transform(x)
    held = None
    if test:
        xt = scaler.transform(basis.transform(a["X_test"][:, cols]))
        held = xt, a["y_test"], a["groups_test"]
    return x, a["y_train"], held, scaler, out


def evaluate(held, comps, state):
    x, y, groups = held
    ll = logsumexp(log_component_terms(y=y, X=x, components=comps, **state), axis=1)
    means = [c.family.mean_from_mu(c.link.inverse(x @ b), extra)
             for c, b, extra in zip(comps, state["betas"], state["extras"])]
    # Marginal predictions must not condition on the held-out outcome.
    pred = np.asarray(state["pi"]) @ np.asarray(means)
    errors = (y-pred)**2
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1/counts[idx]
    return dict(log_score=ll.mean(), rmse=np.sqrt(errors.mean()),
                participant_log_score=np.average(ll, weights=weights),
                participant_rmse=np.sqrt(np.average(errors, weights=weights)))


def starts(x, y, comps, seed, count):
    k = len(comps)
    if k == 2:
        return fixed.fit_starts(x, y, comps, seed, count)
    fits = []
    for j in range(count if k > 1 else 1):
        # Rotate the t across all three clusters for both deterministic initialisers.
        init = ("quantile_glm" if j < k else "kmeans_glm") if j < 2*k else "random"
        try:
            fit = fixed.fit_pem(y=y, X=x, components=comps, seed=prep.seed_for(seed, "fit", j),
                                init=init, cluster_order=np.roll(np.arange(k), j % k).tolist(),
                                min_pi=fixed.FLOOR, joint_polish=True, polish_after=5,
                                polish_max_iter=1000, max_iter=100, stationarity_tol=1e-6,
                                n_starts=1, compute_icl=False)
        except pair.NUMERICAL:
            fit = None
        fits.append(fit if fit is not None and fit.converged else None)
    return fits


def describe(state, key, comps, scaler, data, held):
    # For display only, order repeated Gaussians by fitted scale, not by arbitrary slot.
    order = list(range(len(comps)))
    if [c.family.name for c in comps[:2]] == ["gaussian", "gaussian"]:
        ids = [i for i in order if comps[i].family.name == "gaussian"]
        order[:len(ids)] = sorted(ids, key=lambda i: state["extras"][i]["log_sigma2"])
    active = np.array(list(key)).reshape(len(comps), -1) == "1"
    rows = []
    for i in order:
        coef = scaler.beta_to_original_scale(np.asarray(state["betas"][i]))
        if np.any(coef[1:][~active[i]] != 0):
            raise ValueError("Nonzero masked slope")
        rows.append(dict(family=comps[i].family.name, slot=i, weight=state["pi"][i],
                         extras=state["extras"][i], coefficients=dict(zip(data["columns"], coef)),
                         active=list(np.asarray(data["columns"][1:])[active[i]])))
    return dict(components=rows, scores=evaluate(held, comps, state) if held is not None else None)


def experiment(t):
    x, y, held, scaler, data = prepare(t["spec"])
    comps = components(t["families"])
    out = dict(data=data)
    problem = _recession_issue(x, y, comps[0].family.support.kind)
    if problem:
        return dict(out, issue=problem)
    fits = starts(x, y, comps, t["seed"], t["starts"])
    out["likelihoods"] = [f.loglik if f is not None else None for f in fits]
    full = pair.sel.best(fits, comps)
    if full is None:
        return dict(out, issue="no converged full fit")
    state = pair.state(full)
    dense = "1"*(len(comps)*(x.shape[1]-1))
    out["full"] = describe(state, dense, comps, scaler, data, held)
    out["full"]["boundary"] = pair.boundary(full)
    if not t["select"]:
        return out
    search = profile.search(x, y, comps, state, t["seed"])
    out["search"] = search
    if "issue" in search:
        return dict(out, issue=search["issue"])
    for rule, key in search["decisions"].items():
        selected = search["states"][key]
        ll = logsumexp(log_component_terms(y=y, X=x, components=comps, **selected), axis=1).sum()
        if abs(ll-search["ll"][key]) > 1e-6:
            raise ValueError("Held state not the selected refit")
        out[rule] = describe(selected, key, comps, scaler, data, held)
        info = fixed.vectorized_louis(X=x, y=y, components=comps, information_only=True, **selected)
        out[rule]["bounds"] = [i for i in info.issues if "boundary" in i or "weight" in i]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--starts", type=int, default=8)
    args = p.parse_args()
    run(args.folder/"applications", list(jobs(args.starts)), experiment, args.workers,
        [__file__, profile.__file__, prep.__file__, design_basis.__file__, MANIFEST])
