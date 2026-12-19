"""Fixed-design Gaussian/t bootstrap for two named slope differences."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, poch

from experiments.revision.inference_study.fixed import FLOOR, generate
from experiments.revision.inference_study.joint_profile import (
    ANCHOR, C, FREE, NULL, TANGENT, adequate, exchange, squared_distance,
)
from mixglm.inference import vectorized_louis


# The optimiser uses q=2/nu so its derivative does not vanish at either
# df limit. All archived estimates use the library's log(nu-2) coordinate.
QMIN, QMAX = 2/(2+1e6), 2/(2+1e-8)
LOGIT_MAX = np.log((1-FLOOR)/FLOOR)
BOUNDS = [(None, None)]*14
BOUNDS[0] = (-LOGIT_MAX, LOGIT_MAX)
BOUNDS[6] = BOUNDS[12] = (np.log(1e-8), np.log(1e8))
BOUNDS[13] = (QMIN, QMAX)


def objective(theta, x, y):
    """Fused mean negative log likelihood and gradient for repeated inner solves."""
    q = theta[13]
    normal = y - x @ theta[1:6]
    student = y - x @ theta[7:12]
    ig, it = np.exp(-theta[6]), np.exp(-2*theta[12])
    z2 = ig*normal**2
    u = .5*q*it*student**2
    logterm = np.log1p(u)
    a = -np.logaddexp(0., -theta[0]) - .5*(np.log(2*np.pi)+theta[6]+z2)
    b = (-np.logaddexp(0., theta[0]) + np.log(poch(1/q, .5)) + .5*np.log(q/(2*np.pi))
         - theta[12] - (1/q+.5)*logterm)
    tau = expit(a-b)
    w = 1-tau
    g = np.empty(14)
    g[0] = tau.sum()-len(y)*expit(theta[0])
    g[1:6] = x.T @ (tau*normal*ig)
    g[6] = .5*tau @ (z2-1)
    ratio = (1+.5*q)*it/(1+u)
    g[7:12] = x.T @ (w*student*ratio)
    g[12] = w @ (student**2*ratio-1)
    # Expansion of the normalising-constant derivative avoids subtracting
    # nearly equal digammas at the Gaussian limit.
    dc = (-.125+q*q/64 if q < .001 else
          (digamma(1/q)-digamma(1/q+.5)+.5*q)/(q*q))
    g[13] = w @ (dc+(logterm-(1+.5*q)*u/(1+u))/(q*q))
    return -np.logaddexp(a, b).mean(), -g/len(y)


def initial(x, y):
    # Split pooled residuals along the specified null direction. No latent
    # labels, generating slopes or parent-sample estimates enter the search.
    pooled = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y-x @ pooled
    mask = residual*(x[:, 1:3] @ NULL) >= 0
    if min(mask.sum(), (~mask).sum()) < x.shape[1]+1:
        mask = residual >= np.median(residual)
    t = np.zeros(14)
    t[13] = .25
    for rows, block in ((mask, slice(1, 6)), (~mask, slice(7, 12))):
        t[block] = np.linalg.lstsq(x[rows], y[rows], rcond=None)[0]
    return t


def solve(x, y, starts, restricted):
    basis = TANGENT if restricted else np.eye(14)
    offset = ANCHOR if restricted else np.zeros(14)
    bounds = [BOUNDS[i] for i in FREE] if restricted else BOUNDS

    def fun(z):
        f, g = objective(offset + basis @ z, x, y)
        return f, basis.T @ g

    candidates = []
    for t in starts:
        ans = minimize(fun, basis.T @ t, method="L-BFGS-B", jac=True, bounds=bounds,
                       options=dict(gtol=1e-9, ftol=1e-14, maxiter=500, maxls=50))
        if np.isfinite(ans.fun):
            candidates.append((float(ans.fun), offset+basis @ ans.x))
    return min(candidates, key=lambda a: a[0], default=(np.inf, None))


def library_params(t):
    theta = t.copy()
    theta[13] = np.clip(np.log(2/t[13]-2), np.log(1e-8), np.log(1e6))
    return theta, dict(pi=expit(np.array([t[0], -t[0]])), betas=[t[1:6], t[7:12]],
                       extras=[dict(log_sigma2=t[6]), dict(log_sigma=t[12], log_nu_m2=theta[13])])


def check(x, y, comps, t, restricted):
    """Certify the selected solution, never substitute a lower but easier fit."""
    theta, params = library_params(t)
    v = vectorized_louis(X=x, y=y, components=comps, min_pi=FLOOR,
                         information_only=True, **params)
    f, g = objective(t, x, y)
    if abs(v.loglik + len(y)*f) > 1e-6 or (restricted and max(abs(C @ theta - NULL)) > 1e-9):
        raise ValueError("Likelihood or null mismatch")
    basis = TANGENT if restricted else np.eye(14)
    face = None
    if t[13] == QMIN or t[13] == QMAX:
        face = "upper" if t[13] == QMIN else "lower"
        if (g[13] if face == "upper" else -g[13]) < -1e-6:
            return "df direction", face, v
        basis = basis[:, :-1]
    for issue in v.issues:
        if issue == "not stationary" or (face and "log_nu_m2" in issue):
            continue
        return issue, face, v
    if max(abs(basis.T @ g)) > 1e-6 or abs(g[0]) > 2e-6*params["pi"].prod():
        return "score", face, v
    info = basis.T @ v.info @ basis
    s = basis.T @ v.score
    if not adequate(info):
        return "curvature", face, v
    if s @ np.linalg.solve(info, s) > 1e-4:
        return "scaled score", face, v
    return None, face, v


def fit_pair(x, y, comps, save=False):
    start = initial(x, y)
    _, null = solve(x, y, [start, exchange(start)], True)
    if null is None:
        return dict(error="restricted: no finite solution")
    # Include the nested solution as a feasible start. Also explore both
    # assignments with a moderate df even if the null is at a df bound.
    other = exchange(null)
    other[13] = .25
    _, full = solve(x, y, [null, other, start], False)
    if full is None:
        return dict(error="unrestricted: no finite solution")
    result = {}
    for name, t in (("restricted", null), ("unrestricted", full)):
        issue, face, v = check(x, y, comps, t, name == "restricted")
        if face:
            result[name+"_df"] = face
        if save:
            result[name] = dict(theta=v.theta_hat.tolist(), ll=v.loglik)
        if issue:
            result["error"] = name+": "+issue
            return result
        if name == "restricted":
            ll0 = v.loglik
    if v.loglik < ll0-1e-6:
        result["error"] = "nesting"
        return result
    result["lr"] = 2*max(0., v.loglik-ll0)
    if save and "unrestricted_df" not in result:
        cov = C @ np.linalg.solve(v.info, C.T)
        result["wald"] = squared_distance(C @ v.theta_hat, cov, NULL)
    return result


def simulate(x, theta, rng):
    """Generate from the fitted joint null in library coordinates, conditional on X."""
    if max(abs(C @ theta - NULL)) > 1e-9:
        raise ValueError("Bootstrap parent is not on the specified null")
    normal = rng.random(len(x)) < expit(theta[0])
    y = np.empty(len(x))
    y[normal] = (x[normal] @ theta[1:6] +
                 np.exp(theta[6]/2)*rng.standard_normal(normal.sum()))
    y[~normal] = (x[~normal] @ theta[7:12] +
                  np.exp(theta[12])*rng.standard_t(2+np.exp(theta[13]), (~normal).sum()))
    return y


def rank_bounds(observed, draws):
    """Retain the planned denominator; bound ranks for non-computable draws."""
    exceed = sum(d["lr"] >= observed for d in draws if "lr" in d)
    missing = sum("lr" not in d for d in draws)
    return [(1+exceed)/(1+len(draws)), (1+exceed+missing)/(1+len(draws))]


def experiment(task, b):
    std, y, comps, scaler, truth = generate("gaussian_t", task["n"], task["h"], task["seed"])
    x = std * scaler.scale_ + scaler.mean_
    fit = fit_pair(x, y, comps, save=True)
    if "lr" not in fit:
        return fit
    beta = np.array(fit["unrestricted"]["theta"])[[1, 2, 3, 4, 5, 7, 8, 9, 10, 11]].reshape(2, 5)
    true = np.array(truth["beta_input_scale"])
    fit["reversed"] = bool(np.linalg.norm(beta-true[::-1]) < np.linalg.norm(beta-true))
    parent = np.array(fit["restricted"]["theta"])
    draws = []
    for stream in np.random.SeedSequence(task["boot_seed"]).spawn(b):
        response = simulate(x, parent, np.random.default_rng(stream))
        draws.append(fit_pair(x, response, comps))
    fit["draws"] = draws
    fit["p_bounds"] = rank_bounds(fit["lr"], draws)
    return fit
