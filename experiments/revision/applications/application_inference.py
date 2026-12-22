"""Unpenalised fixed-pair inference. Never infer from a selected support."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from experiments.revision.applications import application_validation as v, frozen_applications as f
from mixglm.inference.hypotheses import linear_wald
from mixglm.inference.vectorized import vectorized_louis, _derivatives


def row_scores(x, y, comps, state, idx):
    terms = f.c.app.log_component_terms(X=x, y=y, components=comps, **state)
    w = softmax(terms, axis=1)
    scores = np.zeros((len(y), len(idx.names)))
    scores[:, 0] = w[:, 0]-state["pi"][0]
    for k, spec in enumerate(comps):
        mu = spec.link.inverse(x @ state["betas"][k])
        g, _ = _derivatives(spec.family, y, mu, state["extras"][k])
        scores[:, idx.beta_slices[k]] = x*(w[:, k]*g[:, 0])[:, None]
        scores[:, idx.extra_slices[k]] = w[:, k, None]*g[:, 1:]
    return scores


def sandwich_se(influence, units=None):
    if units is None:
        return np.linalg.norm(influence, axis=0)
    labels, index = np.unique(units, return_inverse=True)
    if len(labels) < 2:
        raise ValueError("Insufficient independent groups")
    sums = np.zeros((len(labels), influence.shape[1]))
    np.add.at(sums, index, influence)
    return np.sqrt(len(labels)/(len(labels)-1))*np.linalg.norm(sums, axis=0)


def inference(name, x, y, groups, scaler, names, state, likelihood):
    comps = f.c.components(f.PAIRS[name])
    idx = f.c.profile._build_index(comps, x.shape[1])
    rank = np.linalg.matrix_rank(x)
    result = vectorized_louis(X=x, y=y, components=comps, min_pi=f.c.app.fixed.FLOOR, **state)
    np.testing.assert_allclose(result.loglik, likelihood, atol=1e-6, rtol=0.)
    eta = x @ np.array(state["betas"]).T
    issues = [*result.issues, *result.restrictions]
    if rank != x.shape[1]:
        issues.append("rank failure")
    if name == "rand" and (np.exp(eta) <= 1e-12).any():
        issues.append("mean floor")
    out = dict(n=len(x), units=len(np.unique(groups)), rank=int(rank), design_columns=x.shape[1],
               design_condition=np.linalg.cond(x), npar=len(idx.names), ll=result.loglik,
               components=f.PAIRS[name], weights=state["pi"], nuisance=state["extras"],
               issues=issues, eigenvalue_min=np.linalg.eigvalsh(result.info)[0],
               information_condition=result.condition if np.isfinite(result.condition) else None,
               stationarity=result.stationarity, derivative_sources=result.derivative_sources,
               predictor_ranges=list(zip(eta.min(axis=0), eta.max(axis=0))))
    if issues:
        return out
    out["newton_decrement"] = result.newton_decrement
    scores = row_scores(x, y, comps, state, idx)
    np.testing.assert_allclose(scores.sum(axis=0), result.score, rtol=0., atol=1e-7)
    influence = scores @ result.cov
    # Back-transform every coefficient, keeping both component blocks in one covariance.
    eye = np.eye(x.shape[1])
    block = np.column_stack([scaler.beta_to_original_scale(e) for e in eye])
    mapping = np.eye(len(idx.names))
    for sl in idx.beta_slices:
        mapping[sl, sl] = block
    beta = mapping @ result.theta_hat
    cov = mapping @ result.cov @ mapping.T
    se = np.sqrt(np.diag(cov))
    row = sandwich_se(influence @ mapping.T)
    grouped = sandwich_se(influence @ mapping.T, groups)
    out["coefficients"] = []
    for sl in idx.beta_slices:
        out["coefficients"].append({nm: dict(estimate=beta[j], se=se[j], row_se=row[j],
                                             grouped_se=grouped[j])
                                    for j, nm in enumerate(names, sl.start)})
    age, sex = ("xage", "female") if name == "rand" else ("RIDAGEYR", "RIAGENDR")
    contrast = np.zeros((2, len(beta)))
    for i, field in enumerate((age, sex)):
        for sign, sl in zip((1, -1), idx.beta_slices):
            contrast[i, sl.start+names.index(field)] = sign*(10 if i == 0 else 1)
    matrix = contrast @ mapping
    test = linear_wald(result, matrix)
    np.testing.assert_allclose(test.estimate, contrast @ beta, atol=1e-10)
    effects = influence @ matrix.T
    out["joint"] = dict(chi2=test.statistic, df=test.df, p_reference=test.pvalue,
                        covariance=test.covariance)
    out["contrasts"] = {}
    for i, field in enumerate(("age_10", "female")):
        out["contrasts"][field] = dict(log_difference=test.estimate[i], se=test.se[i],
            ci=test.intervals[i], ratio=np.exp(test.estimate[i]), ratio_ci=np.exp(test.intervals[i]),
            row_se=sandwich_se(effects)[i], grouped_se=sandwich_se(effects, groups)[i])
    return out


def run(root, name):
    cfg = f.check(root)
    base = root/f.VERSION
    validation = base/(name+"_validation.json")
    freeze_sha = f.sha256((base/"freeze.json").read_bytes())
    if json.loads(validation.read_bytes())["freeze"] != freeze_sha:
        raise ValueError("Score the frozen prediction specification before inference")
    if name == "nhanes":
        x, y, groups, scaler, names, split = f.survey(root)
        comps = f.c.components(f.PAIRS[name])
        fits = f.c.app.starts(x, y, comps, cfg["inference_seeds"][name], 32)
        fit = f.c.app.pair.sel.best(fits, comps)
        starts = [z.loglik if z is not None else None for z in fits]
        if fit is not None:
            state, ll = f.c.app.pair.state(fit), fit.loglik
    else:
        x, y, _, scaler, names, groups, split = f.rand_data(root, 5)
        full_sample = next(r for t, r in f.report.records(base/"rand")
                     if t["fold"] == 5 and tuple(t["families"]) == f.PAIRS[name])
        starts, fit = full_sample["starts"], full_sample.get("full")
        if fit is not None:
            _, state = v.restore(fit, names, scaler)
            ll = fit["ll"]
    if names != cfg["columns"][name] or f.sha256(f.encoded(split.tolist())) != cfg["splits"][name]:
        raise ValueError("Inference inputs changed")
    result = (dict(issues=["No converged dense solution"]) if fit is None
              else inference(name, x, y, groups, scaler, names, state, ll))
    v.record(base/(name+"_inference.json"), dict(result, starts=starts, freeze=freeze_sha,
             validation=f.sha256(validation.read_bytes()), source=f.sha256(Path(__file__).read_bytes())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("name", choices=f.PAIRS)
    args = p.parse_args()
    run(args.folder, args.name)
