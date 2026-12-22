import json
from math import exp

import numpy as np
from scipy.special import expit

from experiments.revision.applications.rand_data import separation_lp
from mixglm.em.pem import fit_pem, first_order_diagnostics
from reproduction.rand.inputs import HERE, WORK, inputs
from reproduction.rand.model import RandModel


def assess(m, theta, native):
    raw = m.loglik(theta)
    if abs(raw-native) > 1e-4:
        raise ValueError(f"Check discrepancy: {raw=} {native=}")
    check = first_order_diagnostics(y=m.y, X=m.x, components=m.components,
                                    **m.state(theta), tolerance=1e-5)
    score = np.max(np.abs(m.score(theta))) / len(m.y)
    residual = check["stationarity_residual"][0]
    return dict(theta=theta.tolist(), common_loglik=raw, native_loglik=native,
                score_inf_per_obs=score, residual=residual,
                stationary=bool(check["stationarity_passed"][0] and score <= 1e-5))


def draw_pair(m, seed):
    r = json.loads((WORK / f"{seed}.json").read_text())
    t = np.array(r.pop("initial"))
    diff = np.max(np.abs(m.posterior(t) - np.fromfile(WORK / f"{seed}.bin", dtype=float)))
    assert diff < 1.1e-10, diff  # gamlss.mx thresholds memberships below 1e-10.
    if "theta" in r:
        r.update(assess(m, np.array(r["theta"]), r["native_loglik"]))
        r["native_converged"] = all(r["components_converged"]) and r["last_deviance_change"] <= 1e-8
    try:
        fit = fit_pem(y=m.y, X=m.x, components=m.components, initial_state=m.state(t),
                      n_starts=1, max_iter=1000, tol=1e-10, stationarity_tol=1e-5,
                      joint_polish=True, polish_after=25, polish_max_iter=1000)
    except Exception as exc:
        py = dict(seed=seed, error=repr(exc))
    else:
        py = dict(seed=seed, native_converged=bool(fit.converged), iterations=int(fit.n_iter),
                  **assess(m, m.pack(fit), float(fit.loglik)))
    return dict(initial=t.tolist(), max_posterior_difference=diff, gamlss=r, mixglm=py)


def summarise(m, rows, key, lp, *, external=False):
    valid = [row[key] for row in rows if (external or row[key].get("native_converged")) and row[key].get("stationary")]
    if not valid:
        return dict(n_valid=0, withheld="No stationary converged solution")
    best = max(valid, key=lambda a: a["common_loglik"])
    t = np.array(best["theta"])
    I, V = m.original(t)
    np.testing.assert_allclose(m.vectorised(t), I, rtol=1e-8, atol=1e-8)
    eig = np.linalg.eigvalsh(I)
    weight, alpha = expit(t[0]), np.exp(t[6])
    c = m.age
    out = dict(n_valid=len(valid), seed=best["seed"], loglik=best["common_loglik"],
               theta=t.tolist(), nb2_weight=weight, alpha=alpha, eigen_min=eig[0],
               condition=np.linalg.cond(I), age_log_ratio_nb2=-c[2]*t[2],
               age_log_ratio_poisson=c[8]*t[8], D=c@t, ratio=exp(c@t))
    lo, hi = m.components[0].family.bounds_extra()["log_alpha"]
    checks = dict(weight=min(weight,1-weight)>1e-4, dispersion=alpha>1e-5,
                  bounds=lo+1e-5<t[6]<hi-1e-5, lp=lp["success"] and not lp["separation_detected"],
                  information=eig[0]>0 and out["condition"]<=1e12,
                  covariance=V is not None and np.isfinite(V).all() and (np.diag(V)>0).all() and c@V@c>0)
    out["withheld"] = [k for k, v in checks.items() if not v]
    if not out["withheld"]:
        se = np.sqrt(c@V@c)
        out.update(se_louis=se, ci_ratio=np.exp(c@t + np.array([-1,1])*1.959963984540054*se).tolist(),
                   se_without_cross_term=np.sqrt(c[2]**2*(V[2,2]+V[8,8])),
                   age_slope_cov_per_year=-c[2]*c[8]*V[2,8]/100,
                   age_slope_correlation=V[2,8]/np.sqrt(V[2,2]*V[8,8]),
                   age_ratio_nb2=exp(out["age_log_ratio_nb2"]), age_ratio_poisson=exp(out["age_log_ratio_poisson"]))
    return out


if __name__ == "__main__":
    X, y, meta = inputs()
    m = RandModel(X, y, meta["scale_ddof0"][0])
    lp = separation_lp(X, y, ["intercept"] + meta["features"])
    rows = []
    for seed in range(1801, 1806):
        row = draw_pair(m, seed)
        print(seed, [(s, row[s].get("common_loglik"),row[s].get("residual"),row[s].get("error"))
                     for s in ("mixglm","gamlss")], flush=True)
        rows.append(row)
    summary = {k: summarise(m, rows, k, lp) for k in ("mixglm","gamlss")}
    print(summary)
    report = dict(data=meta, separation=lp, paired_starts=rows, selected=summary)
    (HERE/"fits.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
