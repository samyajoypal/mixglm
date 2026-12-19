"""Two-component fixed-model calibration, local alternatives and search checks."""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.stats import chi2

from experiments.revision.prepare_revision_inputs import seed_for, synthetic
from mixglm.em.observed_polish import ObservedObjective
from mixglm.em.pem import fit_pem
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.inference import vectorized_louis, linear_wald
from mixglm.inference.hypotheses import _change_coordinates
from mixglm.inference.louis import _build_index
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec
from mixglm.sim.components import nb2_sampler, poisson_sampler
from mixglm.utils.standardize import Standardizer

register_defaults()
register_links()
FLOOR = 1e-6
PRIMARY = 8
AUDIT = 50
NAMES = ("gaussian_t", "gamma_lognormal", "poisson_nb2")


def generate(dgm, n, h, seed, support=False):
    """Keep the original midpoint slopes and the within-component slope differences."""
    data, meta = synthetic(dict(dgm=dgm, experiment="support" if support else "coverage",
                                n_train=n, n_test=1, data_seed=seed))
    truth = meta["truth"]
    x, y, z = (data[key+"_train"] for key in ("X", "y", "z"))
    if not support:
        beta = np.array(truth["beta_input_scale"])
        change = (h / np.sqrt(n) - (beta[0, 1:3]-beta[1, 1:3]).sum()) / 4
        beta[0, 1:3] += change
        beta[1, 1:3] -= change
        shift = (1-2*z)*change*x[:, 1:3].sum(axis=1)
        if dgm == "gaussian_t":
            y = y + shift
        elif dgm == "gamma_lognormal":
            y = y * np.exp(shift)
        else:
            rng = np.random.default_rng(seed_for(seed, "count-response"))
            for k, sampler in enumerate((poisson_sampler, nb2_sampler)):
                rows = z == k
                mu = np.exp(x[rows] @ beta[k])
                if np.any(mu <= 1e-12):
                    raise ValueError("Clipped synthetic count mean")
                y[rows] = sampler(mu, rng=rng, extra=truth["extras_sampler_scale"][k])
        truth["beta_input_scale"] = beta.tolist()
    families = [FAMILIES.create(name) for name in truth["families"]]
    comps = [ComponentSpec(f, LINKS.create(f.default_link_name)) for f in families]
    scaler = Standardizer().fit(x)
    return scaler.transform(x), y, comps, scaler, truth


def fit_one(x, y, comps, seed, j, warm=None):
    init = ("quantile_glm", "quantile_glm", "kmeans_glm", "kmeans_glm")
    return fit_pem(y=y, X=x, components=comps, seed=seed_for(seed, "fit", j),
                   init=init[j] if j < 4 else "random", n_starts=1,
                   cluster_order=[j % 2, 1-j % 2], initial_state=warm,
                   min_pi=FLOOR, joint_polish=True, polish_after=5, polish_max_iter=1000,
                   max_iter=100, stationarity_tol=1e-6, compute_icl=False)


def fit_starts(x, y, comps, seed, count):
    fits = []
    for j in range(count):
        try:
            result = fit_one(x, y, comps, seed, j)
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError, OverflowError):
            result = None
        fits.append(result if result is not None and result.converged else None)
    return fits


def coordinates(comps, scaler):
    p = len(scaler.scale_)
    idx = _build_index(comps, p)
    a = np.eye(len(idx.names))
    c = np.zeros((2, len(a)))
    for k, s in enumerate(idx.beta_slices):
        a[s, s] = np.column_stack([scaler.beta_to_original_scale(e) for e in np.eye(p)])
        c[:, s.start+1:s.start+3] = (-1)**k*np.eye(2)
    return a, c


def restricted(x, y, comps, fit, contrast):
    """Exact linear null in the fitted slope coordinates; nuisance bounds unchanged."""
    obj = ObservedObjective(y, x, comps, fit.pi, fit.betas, fit.extras, np.zeros(len(y)), 0.)
    if obj.n_mix != 1 or len(obj.x0) != len(contrast):
        raise ValueError("Unexpected restricted parametrisation")
    j = np.argmax(abs(contrast))
    basis = np.delete(np.eye(len(contrast)), j, axis=1)
    basis[j] = -np.delete(contrast, j)/contrast[j]
    projected = obj.x0 - contrast*(contrast @ obj.x0)/(contrast @ contrast)

    def value(v):
        f, g = obj.value_gradient(basis @ v)
        return f, basis.T @ g

    ans = minimize(value, np.delete(projected, j), jac=True, method="L-BFGS-B",
                   bounds=obj.bounds[:j]+obj.bounds[j+1:],
                   options=dict(gtol=1e-9, ftol=1e-14, maxiter=1000, maxls=50))
    t = basis @ ans.x
    pi, beta, extras, _ = obj.unpack(t)
    if np.min(pi) < FLOOR or not np.isfinite(ans.fun):
        return None
    r = vectorized_louis(y=y, X=x, components=comps, pi=pi, betas=beta, extras=extras,
                         min_pi=FLOOR, information_only=True)
    if abs(contrast @ r.theta_hat) > 1e-9 or abs(r.loglik+len(y)*ans.fun) > 1e-6:
        raise ValueError("Constrained optimisation mismatch")
    tangent = null_space(contrast[None, :])
    score = tangent.T @ r.score
    if np.max(abs(score))/len(y) > 1e-6 or abs(r.score[0])/(2*len(y)*pi.prod()) > 1e-6:
        return None
    info = tangent.T @ r.info @ tangent
    issues = [s for s in r.issues if s != "not stationary"]
    eig = np.linalg.eigvalsh(info)
    if eig[0] <= 0 or eig[-1]/eig[0] > 1e12 or score @ np.linalg.solve(info, score) > 1e-4:
        issues.append("invalid tangent information or large scaled score")
    return dict(ll=r.loglik, issues=issues, theta=r.theta_hat.tolist())


def assess(x, y, comps, scaler, truth, fits):
    good = sorted((j for j, f in enumerate(fits) if f is not None),
                  key=lambda j: -fits[j].loglik)
    out = dict(starts=len(fits), converged=len(good),
               likelihoods=[None if f is None else float(f.loglik) for f in fits])
    if not good:
        return dict(out, issues=["no converged start"])
    best = fits[good[0]]
    a, c = coordinates(comps, scaler)
    r = vectorized_louis(y=y, X=x, components=comps, pi=best.pi, betas=best.betas,
                         extras=best.extras, min_pi=FLOOR)
    if not np.isclose(r.loglik, best.loglik, rtol=0., atol=1e-7):
        raise ValueError("Fit likelihood mismatch")
    raw = _change_coordinates(r, a)
    true = np.array(truth["beta_input_scale"])
    slopes = np.stack([scaler.beta_to_original_scale(b) for b in best.betas])
    out.update(selected=good[0], loglik=r.loglik, issues=r.issues, pi=best.pi.tolist(),
               theta=raw.theta_hat.tolist(), stationarity=r.stationarity,
               condition=r.condition if np.isfinite(r.condition) else None,
               reversed_distance=bool(np.linalg.norm(slopes-true[::-1]) < np.linalg.norm(slopes-true)))
    if r.issues or r.restrictions:
        return out
    d = (true[0]-true[1])[1:3]
    w = linear_wald(raw, c.sum(axis=0))
    joint = linear_wald(raw, c, d)
    out.update(cov=raw.cov.tolist(), delta=float(w.estimate[0]), se=float(w.se[0]),
               wald=w.pvalue, joint_truth=joint.pvalue, covered=bool(
                   w.intervals[0, 0] <= d.sum() <= w.intervals[0, 1]))
    # Keep two distinct likelihood solutions where available, including both
    # possible regression orientations. Truth never determines a starting value.
    candidates = [best]
    for j in good[1:]:
        if np.max(abs(np.array(fits[j].betas)-best.betas)) > 1e-3:
            candidates.append(fits[j])
            break
    restricted_fits = []
    for initial in candidates:
        try:
            fit = restricted(x, y, comps, initial, c.sum(axis=0) @ a)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
            fit = None
        if fit is not None:
            restricted_fits.append(fit)
    if not restricted_fits:
        return dict(out, lr_issue="no stationary restricted fit")
    null = max(restricted_fits, key=lambda fit: fit["ll"])
    out["null"] = null
    if null["issues"]:
        return dict(out, lr_issue="restricted boundary or curvature")
    if null["ll"] > r.loglik + 1e-6:
        return dict(out, lr_issue="restricted likelihood higher")
    out["lr"] = float(chi2.sf(2*max(0., r.loglik-null["ll"]), 1))
    return out


def fixed(task):
    x, y, comps, scaler, truth = generate(task["dgm"], task["n"], task["h"], task["seed"])
    nstarts = AUDIT if task["audit"] else PRIMARY
    fits = fit_starts(x, y, comps, task["seed"], nstarts)
    result = dict(truth=truth, primary=assess(x, y, comps, scaler, truth, fits[:PRIMARY]))
    if task["audit"]:
        result["extended"] = assess(x, y, comps, scaler, truth, fits)
    return result
