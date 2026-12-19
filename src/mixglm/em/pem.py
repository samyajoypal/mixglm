# # src/mixglm/em/pem.py
# from __future__ import annotations

# from dataclasses import dataclass
# from typing import List, Dict, Optional, Tuple, Any, Sequence
# import numpy as np

# from mixglm.model.mixture_glm import ComponentSpec, MixtureGLMResult
# from mixglm.penalties.base import NoPenalty
# from mixglm.families.base import UnivariateFamily

# Array = np.ndarray


# # ----------------------------- helpers: numerics -----------------------------

# def _logsumexp(A: Array, axis: int = 1) -> Array:
    # A = np.asarray(A)
    # m = np.max(A, axis=axis, keepdims=True)
    # return (m + np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True))).squeeze(axis)


# def _safe_softmax_logweights(logw: Array) -> Array:
    # """Row-wise softmax from log-weights (n,K) -> responsibilities (n,K)."""
    # m = np.max(logw, axis=1, keepdims=True)
    # ex = np.exp(logw - m)
    # return ex / np.sum(ex, axis=1, keepdims=True)


# def _finite_diff_grad(f, x: Array, eps: float = 1e-6) -> Array:
    # """Central finite-difference gradient for scalar function f(x)."""
    # x = np.asarray(x, dtype=float)
    # g = np.zeros_like(x)
    # for j in range(x.size):
        # x1 = x.copy()
        # x2 = x.copy()
        # h = eps * (1.0 + abs(x[j]))
        # x1[j] += h
        # x2[j] -= h
        # g[j] = (f(x1) - f(x2)) / (2.0 * h)
    # return g


# def _weighted_least_squares_beta(X: Array, y_tgt: Array, w: Array, ridge: float = 0.0) -> Array:
    # """
    # Weighted least squares for initialization:
        # argmin_b sum_i w_i (y_tgt_i - x_i^T b)^2 + ridge * ||b||^2
    # """
    # w = np.asarray(w, dtype=float)
    # sw = np.sqrt(np.clip(w, 0.0, None))
    # Xw = X * sw[:, None]
    # yw = y_tgt * sw
    # p = X.shape[1]
    # if ridge > 0:
        # # augment with sqrt(ridge)*I
        # Xw = np.vstack([Xw, np.sqrt(ridge) * np.eye(p)])
        # yw = np.concatenate([yw, np.zeros(p)])
    # b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    # return b


# # ----------------------------- helpers: init strategies -----------------------------

# def _init_tau_quantile(y: Array, K: int) -> Array:
    # n = y.shape[0]
    # qs = np.quantile(y, np.linspace(0, 1, K + 1))
    # # make strict increasing bounds
    # qs[0] -= 1e-12
    # qs[-1] += 1e-12
    # z = np.zeros(n, dtype=int)
    # for k in range(K):
        # mask = (y > qs[k]) & (y <= qs[k + 1])
        # z[mask] = k
    # tau = np.full((n, K), 0.1 / max(K - 1, 1), dtype=float)
    # tau[np.arange(n), z] = 0.9
    # tau /= tau.sum(axis=1, keepdims=True)
    # return tau


# def _init_tau_random(n: int, K: int, rng: np.random.Generator) -> Array:
    # A = rng.gamma(shape=1.0, scale=1.0, size=(n, K))
    # return A / A.sum(axis=1, keepdims=True)


# def _kmeans_1d(y: Array, K: int, rng: np.random.Generator, n_iter: int = 25) -> Tuple[Array, Array]:
    # """Simple 1D k-means: returns (centers, labels)."""
    # y = y.astype(float)
    # n = y.size
    # # init centers by random samples
    # centers = rng.choice(y, size=K, replace=False) if n >= K else np.linspace(y.min(), y.max(), K)
    # labels = np.zeros(n, dtype=int)
    # for _ in range(n_iter):
        # # assign
        # d2 = (y[:, None] - centers[None, :]) ** 2
        # new_labels = np.argmin(d2, axis=1)
        # if np.all(new_labels == labels):
            # break
        # labels = new_labels
        # # update centers
        # for k in range(K):
            # mask = labels == k
            # if np.any(mask):
                # centers[k] = y[mask].mean()
            # else:
                # centers[k] = rng.choice(y)
    # return centers, labels


# def _init_tau_kmeans_y(y: Array, K: int, rng: np.random.Generator) -> Array:
    # _, labels = _kmeans_1d(y, K, rng=rng)
    # n = y.size
    # tau = np.full((n, K), 0.1 / max(K - 1, 1), dtype=float)
    # tau[np.arange(n), labels] = 0.9
    # tau /= tau.sum(axis=1, keepdims=True)
    # return tau


# # ----------------------------- M-step solvers -----------------------------

# def _prox_soft_threshold(v: Array, thresh: float) -> Array:
    # return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


# def _penalty_prox(beta: Array, penalty, step: float) -> Array:
    # # all penalties implement prox (per our BasePenalty)
    # return penalty.prox(beta, step)


# def _optimize_beta_proxgrad(
    # X: Array,
    # y: Array,
    # tau_k: Array,
    # comp: ComponentSpec,
    # beta0: Array,
    # extra_k: Dict[str, Any],
    # max_iter: int = 200,
    # tol: float = 1e-6,
# ) -> Array:
    # """
    # Proximal gradient on beta for component k:
        # minimize  f(beta) + P(beta),
    # where f(beta) = -sum_i tau_ik log f(y_i; mu_i(beta), extra_k).

    # Gradient of f(beta) is approximated by finite differences (generic, slow but robust).
    # Later we can replace with analytic gradients or autodiff.
    # """
    # beta = beta0.astype(float).copy()
    # penalty = comp.penalty
    # family = comp.family
    # link = comp.link

    # def smooth_obj(b: Array) -> float:
        # mu = link.inverse(X @ b)
        # return family.component_nll(y=y, mu=mu, extra=extra_k, weights=tau_k)

    # # initial step size (backtracking will adapt)
    # step = 1e-2
    # f_old = smooth_obj(beta) + penalty.value(beta)

    # for _ in range(max_iter):
        # g = _finite_diff_grad(smooth_obj, beta)
        # beta_try = _penalty_prox(beta - step * g, penalty, step)

        # f_try = smooth_obj(beta_try) + penalty.value(beta_try)

        # # backtracking if not improved
        # bt = 0
        # while f_try > f_old and bt < 20:
            # step *= 0.5
            # beta_try = _penalty_prox(beta - step * g, penalty, step)
            # f_try = smooth_obj(beta_try) + penalty.value(beta_try)
            # bt += 1

        # if abs(f_old - f_try) / (1.0 + abs(f_old)) < tol:
            # beta = beta_try
            # break

        # beta = beta_try
        # f_old = f_try

    # return beta


# def _optimize_extra_scipy(
    # X: Array,
    # y: Array,
    # tau_k: Array,
    # comp: ComponentSpec,
    # beta_k: Array,
    # extra0: Dict[str, Any],
    # max_iter: int = 200,
# ) -> Dict[str, Any]:
    # """
    # Optimize nuisance parameters for a component using SciPy if available.
    # Falls back to no optimization if SciPy is not installed.

    # We optimize in the family-transformed space.
    # """
    # family = comp.family
    # link = comp.link

    # names = family.extra_param_names
    # if len(names) == 0:
        # return {}

    # try:
        # from scipy.optimize import minimize
    # except Exception:
        # # keep initial values
        # return extra0

    # extra_t0 = family.transform_extra(extra0)
    # x0 = np.array([float(extra_t0[n]) for n in names], dtype=float)

    # bounds_dict = family.bounds_extra()
    # bounds = [bounds_dict.get(n, (None, None)) for n in names]

    # def obj(xvec: Array) -> float:
        # extra_t = {n: float(xvec[j]) for j, n in enumerate(names)}
        # extra = family.inverse_transform_extra(extra_t)
        # family.validate_extra(extra)
        # mu = link.inverse(X @ beta_k)
        # return family.component_nll(y=y, mu=mu, extra=extra, weights=tau_k)

    # res = minimize(obj, x0=x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
    # xhat = res.x
    # extra_t_hat = {n: float(xhat[j]) for j, n in enumerate(names)}
    # extra_hat = family.inverse_transform_extra(extra_t_hat)
    # family.validate_extra(extra_hat)
    # return extra_hat


# def _mstep_component(
    # X: Array,
    # y: Array,
    # tau_k: Array,
    # comp: ComponentSpec,
    # beta_k: Array,
    # extra_k: Dict[str, Any],
    # inner_iter: int = 2,
# ) -> Tuple[Array, Dict[str, Any]]:
    # """
    # Alternate between beta update and extra update a few times.
    # """
    # # Update beta given extra (prox-grad works for both smooth + non-smooth penalties)
    # beta_new = beta_k
    # extra_new = extra_k

    # for _ in range(inner_iter):
        # beta_new = _optimize_beta_proxgrad(
            # X=X, y=y, tau_k=tau_k, comp=comp, beta0=beta_new, extra_k=extra_new,
            # max_iter=200, tol=1e-6
        # )
        # extra_new = _optimize_extra_scipy(
            # X=X, y=y, tau_k=tau_k, comp=comp, beta_k=beta_new, extra0=extra_new,
            # max_iter=200
        # )
    # return beta_new, extra_new


# # ----------------------------- objective + IC -----------------------------

# def _penalized_loglik(
    # y: Array,
    # X: Array,
    # components: Sequence[ComponentSpec],
    # pi: Array,
    # betas: List[Array],
    # extras: List[Dict[str, Any]],
# ) -> Tuple[float, float]:
    # """
    # Returns (loglik, penalized_loglik) for current parameters.
    # Penalized loglik = loglik - sum_k P_k(beta_k)
    # """
    # n = y.shape[0]
    # K = len(components)
    # log_terms = np.empty((n, K), dtype=float)

    # for k, comp in enumerate(components):
        # mu = comp.link.inverse(X @ betas[k])
        # ll = comp.family.loglik_component(y=y, mu=mu, extra=extras[k])
        # log_terms[:, k] = np.log(pi[k]) + ll

    # ll_obs = float(np.sum(_logsumexp(log_terms, axis=1)))
    # pen = float(sum(comp.penalty.value(betas[k]) for k, comp in enumerate(components)))
    # return ll_obs, ll_obs - pen


# def _param_count(K: int, p: int, components: Sequence[ComponentSpec]) -> int:
    # # (K-1) mixing proportions + sum_k p betas + sum_k nuisance params
    # extra = sum(comp.family.num_extra_params() for comp in components)
    # return (K - 1) + K * p + extra


# def _aic_bic(loglik: float, pcount: int, n: int) -> Tuple[float, float]:
    # aic = -2.0 * loglik + 2.0 * pcount
    # bic = -2.0 * loglik + np.log(n) * pcount
    # return aic, bic


# def _icl(bic: float, tau: Array) -> float:
    # eps = 1e-15
    # ent = np.sum(tau * np.log(np.clip(tau, eps, 1.0)))
    # return float(bic - 2.0 * ent)


# # ----------------------------- main fitting routine -----------------------------

# def fit_pem(
    # *,
    # y: Array,
    # X: Array,
    # components: Sequence[ComponentSpec],
    # max_iter: int = 200,
    # tol: float = 1e-6,
    # n_starts: int = 5,
    # seed: Optional[int] = None,
    # init: str = "quantile",  # "quantile" | "random" | "kmeans_y"
    # verbose: bool = False,
    # inner_mstep_iter: int = 2,
    # min_pi: float = 1e-6,
    # compute_icl: bool = True,
# ) -> MixtureGLMResult:
    # """
    # Fit a (penalized) mixture-of-GLMs model via multi-start penalized EM.

    # This implementation is deliberately generic:
    # - Works with any UnivariateFamily via loglik_component()
    # - Uses proximal gradient with finite-difference gradient for beta updates
    # - Uses SciPy L-BFGS-B for nuisance parameters (if present)

    # Later, we can replace finite-difference gradients with analytic gradients or autodiff.
    # """
    # y = np.asarray(y)
    # X = np.asarray(X)
    # n, p = X.shape
    # K = len(components)

    # rng = np.random.default_rng(seed)

    # best: Optional[MixtureGLMResult] = None
    # best_ll = -np.inf

    # for s in range(n_starts):
        # # ----- initialization -----
        # if init == "quantile":
            # tau = _init_tau_quantile(y, K)
        # elif init == "random":
            # tau = _init_tau_random(n, K, rng)
        # elif init == "kmeans_y":
            # tau = _init_tau_kmeans_y(y, K, rng)
        # else:
            # raise ValueError("init must be one of: 'quantile', 'random', 'kmeans_y'.")

        # pi = np.clip(tau.mean(axis=0), min_pi, 1.0)
        # pi = pi / pi.sum()

        # betas: List[Array] = []
        # extras: List[Dict[str, Any]] = []

        # # initialize component parameters
        # for k, comp in enumerate(components):
            # w = tau[:, k]
            # # crude target for initialization depending on link
            # if comp.link.name.lower() == "identity":
                # y_tgt = y.astype(float)
            # elif comp.link.name.lower() == "log":
                # y_tgt = np.log(np.clip(y.astype(float), 1e-8, None))
            # else:
                # # fallback: zeros
                # y_tgt = np.zeros_like(y, dtype=float)

            # ridge0 = comp.penalty.lam if comp.penalty.name.lower().startswith("ridge") else 1e-8
            # beta0 = _weighted_least_squares_beta(X, y_tgt, w=w, ridge=ridge0)
            # betas.append(beta0)

            # extra0 = comp.family.initialize_extra(y=y, tau_k=w)
            # comp.family.validate_extra(extra0) if comp.family.num_extra_params() > 0 else None
            # extras.append(extra0)

        # history = {"loglik": [], "obj": []}
        # converged = False

        # # ----- EM loop -----
        # ll_obs, ll_pen = _penalized_loglik(y, X, components, pi, betas, extras)
        # history["loglik"].append(ll_obs)
        # history["obj"].append(ll_pen)

        # for t in range(max_iter):
            # # E-step: compute responsibilities
            # log_terms = np.empty((n, K), dtype=float)
            # for k, comp in enumerate(components):
                # mu = comp.link.inverse(X @ betas[k])
                # ll = comp.family.loglik_component(y=y, mu=mu, extra=extras[k])
                # log_terms[:, k] = np.log(pi[k]) + ll

            # tau = _safe_softmax_logweights(log_terms)

            # # M-step: update pi
            # pi = np.clip(tau.mean(axis=0), min_pi, 1.0)
            # pi = pi / pi.sum()

            # # M-step: update each component (beta_k, extra_k)
            # for k, comp in enumerate(components):
                # beta_k, extra_k = _mstep_component(
                    # X=X, y=y, tau_k=tau[:, k], comp=comp,
                    # beta_k=betas[k], extra_k=extras[k],
                    # inner_iter=inner_mstep_iter,
                # )
                # betas[k] = beta_k
                # extras[k] = extra_k

            # # monitor objective
            # ll_obs_new, ll_pen_new = _penalized_loglik(y, X, components, pi, betas, extras)
            # history["loglik"].append(ll_obs_new)
            # history["obj"].append(ll_pen_new)

            # rel = abs(ll_pen_new - ll_pen) / (1.0 + abs(ll_pen))
            # if verbose:
                # print(f"[start {s+1}/{n_starts}] iter {t+1:03d} | loglik={ll_obs_new:.6f} | obj={ll_pen_new:.6f} | rel={rel:.3e}")

            # if rel < tol:
                # converged = True
                # ll_obs, ll_pen = ll_obs_new, ll_pen_new
                # break

            # ll_obs, ll_pen = ll_obs_new, ll_pen_new

        # # compute IC on unpenalized loglik (standard practice)
        # pcount = _param_count(K=K, p=p, components=components)
        # aic, bic = _aic_bic(loglik=ll_obs, pcount=pcount, n=n)
        # icl_val = _icl(bic=bic, tau=tau) if compute_icl else None

        # res = MixtureGLMResult(
            # converged=converged,
            # n_iter=len(history["obj"]) - 1,
            # loglik=float(ll_obs),
            # bic=float(bic),
            # aic=float(aic),
            # icl=float(icl_val) if icl_val is not None else None,
            # pi=pi.copy(),
            # betas=[b.copy() for b in betas],
            # extras=[dict(ex) for ex in extras],
            # responsibilities=tau.copy(),
            # history=history,
        # )

        # if res.loglik > best_ll:
            # best_ll = res.loglik
            # best = res

    # if best is None:
        # raise RuntimeError("fit_pem failed: no successful start.")

    # return best

# src/mixglm/em/pem.py
from __future__ import annotations

from typing import List, Dict, Optional, Tuple, Any, Sequence, Mapping
from copy import deepcopy
import numpy as np

from mixglm.model.mixture_glm import ComponentSpec, MixtureGLMResult
from mixglm.em.init import InitState, init_parameters
from mixglm.em.responsibilities import compute_responsibilities
from mixglm.em.stopping import StopState

from mixglm.em.mstep import (mstep_component, _analytic_coefficient_gradient,
                            _analytic_extra_gradient, _coefficient_kkt)
from mixglm.families.negative_binomial import NegativeBinomial2Family

Array = np.ndarray

START_STATUS_CODES = {
    "converged": 0.0,
    "max_iter": 1.0,
    "stalled_mstep": 2.0,
    "rejected_decrease": 3.0,
    "rejected_nonfinite": 4.0,
    "start_error": 5.0,
    "invalid_initial": 6.0,
    "step_error": 7.0,
    "not_stationary": 8.0,
    "stationarity_incomplete": 9.0,
}

STATIONARITY_STATUS_CODES = {
    "available": 0.0,
    "no_free_parameters": 1.0,
    "unsupported_derivative": 2.0,
    "clipped_domain": 3.0,
    "nonfinite_derivative": 4.0,
    "invalid_state": 5.0,
    "unsupported_penalty": 6.0,
    "unstable_derivative": 7.0,
}
DEFAULT_STATIONARITY_TOL = 1e-5


def _finite_array(value, shape, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must contain finite real values.")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real values.") from exc
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and contain finite values.")
    return array.copy()


def _validate_extra(family, extra):
    if not isinstance(extra, Mapping):
        raise ValueError("extras entries must be parameter mappings.")
    if set(extra) != set(family.extra_param_names):
        raise ValueError("extras must contain exactly the family's parameter names.")
    for name, value in extra.items():
        _finite_array(value, (), f"extra[{name}]")
    family.validate_extra(extra)
    transformed = family.transform_extra(extra)
    if set(transformed) != set(family.extra_param_names):
        raise ValueError("extras must contain exactly the family's transformed parameters.")
    bounds = family.bounds_extra()
    for name in family.extra_param_names:
        value = float(_finite_array(transformed[name], (), f"extra[{name}]"))
        lo, hi = bounds.get(name, (None, None))
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise ValueError(f"extra[{name}] is outside its transformed parameter bounds.")


def _copy_initial_state(state, components, p, min_pi):
    if isinstance(state, InitState):
        payload = dict(pi=state.pi, betas=state.betas, extras=state.extras)
    elif isinstance(state, Mapping):
        if not all(key in state for key in ("pi", "betas", "extras")):
            raise ValueError("initial_state requires pi, betas and extras.")
        payload = {key: state[key] for key in ("pi", "betas", "extras")}
    else:
        raise ValueError("initial_state must be an InitState or parameter mapping.")
    payload = deepcopy(payload)  # Deliberately never read or copy supplied tau.
    K = len(components)
    pi = _finite_array(payload["pi"], (K,), "pi")
    if np.any(pi < min_pi) or not np.isclose(pi.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("pi must sum to one and satisfy min_pi; warm starts are not projected.")
    if not isinstance(payload["betas"], (list, tuple, np.ndarray)) or len(payload["betas"]) != K:
        raise ValueError("betas must have one vector per component.")
    if not isinstance(payload["extras"], (list, tuple)) or len(payload["extras"]) != K:
        raise ValueError("extras must have one mapping per component.")
    betas, extras = [], []
    for k, comp in enumerate(components):
        beta = _finite_array(payload["betas"][k], (p,), f"betas[{k}]")
        if comp.coef_mask is not None:
            mask = np.asarray(comp.coef_mask)
            if mask.shape != (p,) or not np.all(np.isin(mask, [False, True])):
                raise ValueError(f"coef_mask must be a boolean vector of shape ({p},).")
            if np.any(beta[~mask.astype(bool)] != 0.0):
                raise ValueError(f"betas[{k}] violates coef_mask; warm starts are not projected.")
        extra = payload["extras"][k]
        _validate_extra(comp.family, extra)
        betas.append(beta)
        extras.append(dict(extra))
    return pi, betas, extras


def _stationarity_diagnostics(y, X, components, pi, betas, extras, tau, offset, min_pi, tolerance):
    """First-order residuals of (-loglik + penalty)/n at a retained E-step state.

    Exact family/link implementations and score domains are audited in mstep.
    The stable NB2 nuisance score includes the near-Poisson region. Numerical
    boundary flags are separate from first-order residuals. No FD certificate.
    """
    n = len(y)
    codes = STATIONARITY_STATUS_CODES
    beta_res, beta_status, extra_res, extra_status = [], [], [], []
    for k, comp in enumerate(components):
        mask = np.ones(X.shape[1], dtype=bool) if comp.coef_mask is None else np.asarray(comp.coef_mask, dtype=bool)
        try:
            _validate_extra(comp.family, extras[k])
            if np.any(betas[k][~mask] != 0.0):
                raise ValueError("mask violation")
            valid = True
        except Exception:
            valid = False
        try:
            if not valid:
                raise ValueError("invalid state")
            if not np.any(mask):
                br, bs = 0.0, codes["no_free_parameters"]
            else:
                gradient = _analytic_coefficient_gradient(
                    X=X, y=y, weights=tau[:, k], comp=comp, beta=betas[k],
                    extra=extras[k], offset=offset,
                )
                br = _coefficient_kkt(betas[k], gradient, comp) / n
                bs = codes["available"] if np.isfinite(br) else codes["nonfinite_derivative"]
        except NotImplementedError as exc:
            br, bs = float("inf"), codes.get(str(exc), codes["unsupported_derivative"])
        except Exception:
            br, bs = float("inf"), codes["invalid_state" if not valid else "nonfinite_derivative"]
        beta_res.append(float(br))
        beta_status.append(bs)

        try:
            if not valid:
                raise ValueError("invalid state")
            names = comp.family.extra_param_names
            if not names:
                er, es = 0.0, codes["no_free_parameters"]
            else:
                gradient = _analytic_extra_gradient(
                    X=X, y=y, weights=tau[:, k], comp=comp,
                    beta=betas[k], extra=extras[k], offset=offset,
                ) / n
                if not np.all(np.isfinite(gradient)):
                    raise FloatingPointError("nonfinite score")
                transformed = comp.family.transform_extra(extras[k])
                for j, name in enumerate(names):
                    lo, hi = comp.family.bounds_extra().get(name, (None, None))
                    value = transformed[name]
                    if lo is not None and hi is not None and lo == hi:
                        gradient[j] = 0.0
                    elif lo is not None and value == lo:
                        gradient[j] = min(gradient[j], 0.0)
                    elif hi is not None and value == hi:
                        gradient[j] = max(gradient[j], 0.0)
                er, es = float(np.max(np.abs(gradient), initial=0.0)), codes["available"]
        except NotImplementedError as exc:
            er, es = float("inf"), codes.get(str(exc), codes["unsupported_derivative"])
        except Exception:
            er, es = float("inf"), codes["invalid_state" if not valid else "nonfinite_derivative"]
        extra_res.append(float(er))
        extra_status.append(es)

    try:
        if len(pi) == 1:
            mr, ms = 0.0, codes["no_free_parameters"]
        else:
            gradient = np.zeros(len(pi))
            positive = pi > 0.0
            gradient[positive] = -np.mean(tau[:, positive], axis=0) / pi[positive]
            if not np.all(positive):
                # At pi=0, tau/pi is undefined. Use the actual density ratio.
                from scipy.special import logsumexp
                logpdf = np.column_stack([
                    c.family.loglik_component(y, c.link.inverse(X @ betas[j] + offset), extras[j])
                    for j, c in enumerate(components)
                ])
                normalizer = logsumexp(logpdf[:, positive] + np.log(pi[positive]), axis=1)
                gradient[~positive] = -np.mean(np.exp(logpdf[:, ~positive] - normalizer[:, None]), axis=0)
            if not np.all(np.isfinite(gradient)):
                raise FloatingPointError("nonfinite mixing score")
            free = pi > min_pi
            # Minimize the infinity KKT residual over the simplex multiplier.
            mr = 0.5 * float(np.max(gradient[free]) - np.min(gradient))
            ms = codes["available"]
    except Exception:
        mr, ms = float("inf"), codes["nonfinite_derivative"]
    complete = all(status in (codes["available"], codes["no_free_parameters"])
                   for status in beta_status + extra_status + [ms])
    residual = max(beta_res + extra_res + [mr]) if complete else float("inf")
    # These are descriptive boundary warnings, not derivative availability gates
    # or evidence that a finite interior likelihood maximizer exists.
    near_poisson, extra_bound, link_boundary, zero_recession, inflation_boundary = [], [], [], [], []
    from mixglm.families.poisson import PoissonFamily
    from mixglm.families.zip import ZIPoissonFamily
    from mixglm.families.generalized_poisson import GeneralizedPoissonFamily
    from mixglm.families.zinb import ZINB2Family
    from mixglm.links.log import LogLink
    from scipy.special import expit
    for comp, beta, extra in zip(components, betas, extras):
        near_poisson.append(float(type(comp.family) in (NegativeBinomial2Family, ZINB2Family, GeneralizedPoissonFamily)
                                  and np.exp(extra.get("log_alpha", np.nan)) < 1e-5))
        is_zi = type(comp.family) in (ZIPoissonFamily, ZINB2Family)
        lt = float(extra.get("logit_theta", np.nan))
        inflation_boundary.append(float(is_zi and min(expit(lt), expit(-lt)) < 1e-12))
        transformed = comp.family.transform_extra(extra)
        extra_bound.append(float(any(
            (lo is not None and transformed[name] == lo)
            or (hi is not None and transformed[name] == hi)
            for name, (lo, hi) in comp.family.bounds_extra().items()
            if name in transformed
        )))
        is_log = type(comp.link) is LogLink
        link_boundary.append(float(is_log and np.any(np.abs(X @ beta + offset) >= 700.0)))
        zero_recession.append(float(
            is_log and type(comp.family) in (PoissonFamily, NegativeBinomial2Family, GeneralizedPoissonFamily,
                                             ZIPoissonFamily, ZINB2Family)
            and np.all(y == 0.0) and np.all(X[:, 0] == 1.0)
            and (comp.coef_mask is None or bool(comp.coef_mask[0]))
        ))
    return {
        "stationarity_residual": [float(residual)],
        "stationarity_complete": [float(complete)],
        "stationarity_passed": [float(complete and residual <= tolerance)],
        "stationarity_tolerance": [float(tolerance)],
        "stationarity_beta_residual": beta_res,
        "stationarity_beta_status_code": beta_status,
        "stationarity_extra_residual": extra_res,
        "stationarity_extra_status_code": extra_status,
        "stationarity_mixing_residual": [float(mr)],
        "stationarity_mixing_status_code": [ms],
        "stationarity_near_poisson": near_poisson,
        "stationarity_extra_at_bound": extra_bound,
        "stationarity_log_link_boundary": link_boundary,
        "stationarity_count_zero_recession": zero_recession,
        "stationarity_inflation_boundary": inflation_boundary,
    }


def _mixing_mstep(counts: Array, min_pi: float) -> Array:
    """Maximize sum_k counts[k] * log(pi[k]) with pi >= min_pi, sum(pi) = 1.

    The KKT solution is pi[k] = max(min_pi, counts[k] / eta). Water-filling
    fixes violating coordinates at the bound and reallocates the remaining
    mass proportionally among free coordinates, including zero-count cases.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("counts must be a nonempty one-dimensional array.")
    K = counts.size
    if not np.isfinite(min_pi) or min_pi < 0 or K * min_pi >= 1:
        raise ValueError("min_pi must be finite, nonnegative and satisfy K * min_pi < 1.")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) or not np.any(counts > 0):
        raise ValueError("counts must be finite, nonnegative and have positive sum.")

    # Scaling leaves the maximizer unchanged and avoids overflow in count sums.
    scaled = counts / np.max(counts)
    free = np.ones(K, dtype=bool)
    pi = np.full(K, min_pi, dtype=float)
    while True:
        remaining = 1.0 - min_pi * np.count_nonzero(~free)
        proposal = remaining * (scaled[free] / np.sum(scaled[free]))
        below = proposal < min_pi
        if not np.any(below):
            pi[free] = proposal
            break
        free[np.flatnonzero(free)[below]] = False

    # Correct roundoff on a free coordinate, never by renormalizing bound ones.
    largest = np.flatnonzero(free)[np.argmax(pi[free])]
    corrected = pi[largest] + (1.0 - np.sum(pi))
    if corrected >= min_pi:
        pi[largest] = corrected
    return pi


def _finite_state(pi, betas, extras, tau, *, n: int, p: int, K: int, min_pi: float) -> bool:
    return bool(
        np.shape(pi) == (K,) and np.all(np.isfinite(pi)) and np.all(pi >= min_pi)
        and np.isclose(np.sum(pi), 1.0)
        and len(betas) == K and len(extras) == K
        and all(np.shape(b) == (p,) and np.all(np.isfinite(b)) for b in betas)
        and all(all(np.all(np.isfinite(v)) for v in ex.values()) for ex in extras)
        and np.shape(tau) == (n, K) and np.all(np.isfinite(tau))
        and np.all(tau >= 0) and np.allclose(np.sum(tau, axis=1), 1.0)
    )


# ----------------------------- objective evaluation -----------------------------

def _penalized_objective(
    y: Array,
    X: Array,
    components: Sequence[ComponentSpec],
    pi: Array,
    betas: Sequence[Array],
    extras: Sequence[Dict[str, Any]],
    offset: Array | None = None,
) -> Tuple[float, float, Array]:
    """
    Returns:
      loglik_obs, obj_penalized (= loglik_obs - sum_k P_k(beta_k)), responsibilities tau
    """
    tau, ll_obs = compute_responsibilities(
        y=y, X=X, components=components, pi=pi, betas=betas, extras=extras,
        offset=offset,
    )
    # pen = float(sum(comp.penalty.value(betas[k]) for k, comp in enumerate(components)))
    pen = float(sum(comp.penalty.value(np.asarray(betas[k], dtype=float)[1:]) for k, comp in enumerate(components)))

    return float(ll_obs), float(ll_obs - pen), tau


def first_order_diagnostics(
    *, y, X, components, pi, betas, extras, offset=None, min_pi=1e-6,
    tolerance=DEFAULT_STATIONARITY_TOL,
) -> Dict[str, List[float]]:
    """Recompute observed-objective KKT diagnostics; never accept supplied tau.

    All residuals use the objective (-loglik + sum(P))/n, in the supplied
    coefficient coordinates and transformed nuisance coordinates. The overall
    residual is the maximum block infinity norm, or inf if any block is
    unavailable. ``complete`` means every free block was evaluated, not that
    it passed. ``passed`` requires complete coverage and residual <= tolerance.
    This is a numerical first-order check, not a local/global optimum proof.

    Audited pairs: Gaussian, Student-t, skew-normal and lognormal with identity;
    Poisson, NB2, GP-1, GP-2, ZIP, ZINB, Gamma and inverse Gaussian with log. Clipped score
    domains and other family/link/penalty implementations remain incomplete;
    see STATIONARITY_STATUS_CODES. Separate numerical-boundary flags describe
    near-Poisson dispersion, near-degenerate inflation, nuisance bounds,
    log-link clipping, and the all-zero count intercept recession (a sufficient,
    not exhaustive check). No general separation or MLE-existence test is run.
    Passing first-order tolerance does not establish a finite interior MLE,
    identification, regularity, or validity of Louis/Wald inference. A false
    boundary flag does not establish any of these properties either.
    Bound nuisance parameters use one-sided KKT conditions. Coefficient masks
    are equality constraints, and intercepts are unpenalized. Mixing residuals
    include the simplex and min_pi bounds, including zero mixing weights.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or min(X.shape) < 1 or not np.all(np.isfinite(X)):
        raise ValueError("X must be a finite nonempty matrix.")
    y = _finite_array(y, (len(X),), "y")
    offset = np.zeros(len(y)) if offset is None else _finite_array(offset, (len(y),), "offset")
    if not components or not np.isfinite(min_pi) or min_pi < 0 or len(components) * min_pi >= 1:
        raise ValueError("min_pi must satisfy 0 <= K * min_pi < 1 with K > 0.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")
    pi, betas, extras = _copy_initial_state(dict(pi=pi, betas=betas, extras=extras),
                                           components, X.shape[1], min_pi)
    ll, obj, tau = _penalized_objective(y, X, components, pi, betas, extras, offset)
    if not np.isfinite(obj) or not np.isfinite(ll) or not np.all(np.isfinite(tau)):
        raise ValueError("Parameters must yield a finite objective and responsibilities.")
    return _stationarity_diagnostics(y, X, components, pi, betas, extras, tau,
                                     offset, min_pi, tolerance)


# ----------------------------- main fitting routine -----------------------------

def fit_pem(
    *,
    y: Array,
    X: Array,
    components: Sequence[ComponentSpec],
    max_iter: int = 200,
    tol: float = 1e-6,
    n_starts: int = 5,
    seed: Optional[int] = None,
    init: str = "quantile",  # "quantile" | "random" | "kmeans_y"
    verbose: bool = False,
    inner_mstep_iter: int = 2,
    min_pi: float = 1e-6,
    compute_icl: bool = True,
    offset: Array | None = None,
    initial_state: InitState | Mapping[str, Any] | None = None,
    stationarity_tol: float | None = None,
    cluster_order: Sequence[int] | None = None,
    joint_polish: bool = False,
    polish_after: int = 25,
    polish_max_iter: int = 1000,
) -> MixtureGLMResult:
    """
    Multi-start penalized EM (GEM) for mixture-of-GLMs.

    E-step:
      tau_{ik} = pi_k f_k(y_i | x_i) / sum_j pi_j f_j(y_i | x_i)

    M-step (GEM):
      pi_k <- max(min_pi, sum_i tau_{ik} / eta), choosing eta so sum_k pi_k = 1
      beta_k, extra_k <- alternating analytic smooth/prox-grad + scipy optimize

    Exact constrained mixing updates and nonworsening beta/nuisance updates
    at fixed responsibilities provide the penalized-Q (GEM) condition. The
    outer observed-objective rollback is an additional numerical safeguard,
    not a substitute for that condition. Require 0 <= K * min_pi < 1.

    Prefer finite converged starts, ranked by the penalized objective. If none
    converges, return the best finite retained state with converged=False.

    history['obj'] and ['loglik'] contain retained states (including rollback).
    ['step_obj'] and ['step_accepted'] record each attempted outer step. Parallel
    ['start_obj', 'start_loglik', 'start_converged', 'start_admissible',
     'start_n_iter', 'start_status_code'] lists describe all starts in order.
    ['selected_start'] contains the zero-based winner. Status codes are defined
    by START_STATUS_CODES; all added history values remain lists of numbers.

    initial_state: InitState or mapping with pi, betas, extras. Runs exactly
    one supplied start, ignoring n_starts and init; tau is never trusted.
    Parameters must already be feasible for the current masks/min_pi/bounds
    and use the current X coordinates. They are deep-copied, not projected;
    invalid supplied states raise ValueError, without a cold-start fallback.

    stationarity_tol: tolerance on first-order residuals of the objective/n
    (recommended 1e-5). Supplied starts require this check, using 1e-5 when
    omitted. Ordinary calls with None retain legacy objective stopping;
    their converged flag alone is NOT an all-block stationarity certificate.
    Every retained result reports final diagnostics from first_order_diagnostics
    in history, plus stationarity_required. Each residual/status block is a
    K-entry list (mixing is a singleton), not a per-iteration trajectory.
    start_stationarity_{residual,complete,passed} describe all starts.
    Strict mode can accept an already stationary warm state without a sweep;
    otherwise small improvement must also pass the complete diagnostic.
    Unavailable checks never establish strict convergence.
    Strict convergence is numerical first-order stationarity only. Separated
    count models can pass at finite iterates despite having no finite MLE.
    Existence, identification and regular Louis/Wald inference require separate
    checks; neither converged nor stationarity_passed establishes them.

    joint_polish: opt-in hybrid method. After at most polish_after EM sweeps,
    or an earlier stall, use analytical observed-likelihood optimization for
    at most polish_max_iter additional iterations. This is a direct-likelihood
    phase, not a Q-function/GEM update. It preserves the original penalized
    objective through a separate nonworsening acceptance check and reports
    its iteration count separately. Neither phase guarantees a global optimum.
    cluster_order: optional assignment of y clusters to family slots, applied
    before family-specific initialization; ignored for supplied warm states.
    """
    y = np.asarray(y)
    X = np.asarray(X)
    if X.ndim != 2 or y.shape != (len(X),) or np.iscomplexobj(X) or np.iscomplexobj(y):
        raise ValueError("X must be a real matrix and y a matching one-dimensional vector.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain only finite values.")
    n, p = X.shape
    K = len(components)
    if n < 1 or p < 1 or K < 1 or n_starts < 1 or max_iter < 1 or inner_mstep_iter < 1:
        raise ValueError("Data dimensions, component count, starts and iterations must be positive.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    if not np.isfinite(min_pi) or min_pi < 0 or K * min_pi >= 1:
        raise ValueError("min_pi must be finite, nonnegative and satisfy K * min_pi < 1.")
    strict_stationarity = initial_state is not None or stationarity_tol is not None or joint_polish
    if polish_after < 1 or polish_max_iter < 1:
        raise ValueError("polish_after and polish_max_iter must be positive.")
    diagnostic_tol = DEFAULT_STATIONARITY_TOL if stationarity_tol is None else stationarity_tol
    if not np.isfinite(diagnostic_tol) or diagnostic_tol <= 0:
        raise ValueError("stationarity_tol must be finite and positive.")
    for comp in components:
        if comp.coef_mask is not None and np.shape(comp.coef_mask) != (p,):
            raise ValueError(f"coef_mask must have shape ({p},); got {np.shape(comp.coef_mask)}.")
        if comp.coef_mask is not None and not np.all(np.isin(comp.coef_mask, [False, True])):
            raise ValueError("coef_mask must contain boolean or zero/one values.")
    offset_use = np.zeros(n, dtype=float) if offset is None else np.asarray(offset, dtype=float).reshape(-1)
    if offset_use.shape != (n,):
        raise ValueError(f"offset must have shape ({n},); got {offset_use.shape}.")
    if not np.all(np.isfinite(offset_use)):
        raise ValueError("offset must contain only finite values.")

    supplied = None
    if initial_state is not None:
        supplied = _copy_initial_state(initial_state, components, p, min_pi)
        n_starts = 1

    rng = np.random.default_rng(seed)

    best: Optional[MixtureGLMResult] = None
    best_key = (False, -np.inf)
    selected_start = -1
    start_history = {key: [] for key in (
        "start_obj", "start_loglik", "start_converged", "start_admissible",
        "start_n_iter", "start_status_code",
        "start_stationarity_residual", "start_stationarity_complete", "start_stationarity_passed",
    )}
    last_error = ""

    for s in range(n_starts):
        # ----- initialization -----
        initial_status = "invalid_initial"
        ll_obs = obj_pen = float("nan")
        try:
            if supplied is None:
                init_state = init_parameters(
                    y=y, X=X, components=components, init=init, rng=rng,
                    min_pi=min_pi, offset=offset_use,
                    **({"cluster_order": cluster_order} if cluster_order is not None else {}),
                )
                pi = init_state.pi.copy()
                # Repair the legacy initializer's clip/normalize only when needed.
                if np.any(pi < min_pi):
                    pi = _mixing_mstep(pi, min_pi)
                betas = [b.copy() for b in init_state.betas]
                extras = deepcopy(init_state.extras)
            else:
                pi, betas, extras = deepcopy(supplied)
            ll_obs, obj_pen, tau = _penalized_objective(
                y, X, components, pi, betas, extras, offset=offset_use
            )
            admissible = (
                np.isfinite(ll_obs) and np.isfinite(obj_pen)
                and _finite_state(pi, betas, extras, tau, n=n, p=p, K=K, min_pi=min_pi)
            )
        except Exception as exc:
            if supplied is not None:
                raise ValueError(f"Invalid initial_state objective: {exc}") from exc
            admissible = False
            initial_status = "start_error"
            last_error = str(exc)
        if not admissible:
            if supplied is not None:
                raise ValueError("initial_state must yield a finite admissible objective and responsibilities.")
            for key, value in zip(start_history, (
                obj_pen, ll_obs, 0.0, 0.0, 0.0, START_STATUS_CODES[initial_status],
                float("inf"), 0.0, 0.0,
            )):
                start_history[key].append(float(value))
            continue

        history = {"loglik": [], "obj": [], "step_obj": [], "step_accepted": []}
        history["loglik"].append(ll_obs)
        history["obj"].append(obj_pen)

        stopper = StopState(tol=tol, max_iter=max_iter, min_iter=1)
        stopper.last_obj = obj_pen

        converged = False
        reason = "max_iter"
        final_diagnostic = None
        if supplied is not None:
            final_diagnostic = _stationarity_diagnostics(
                y, X, components, pi, betas, extras, tau, offset_use, min_pi, diagnostic_tol)
            if final_diagnostic["stationarity_passed"][0]:
                converged, reason = True, "converged"

        for t in range(0 if converged else max_iter):
            if joint_polish and t >= polish_after:
                break
            # Stage the whole sweep so rejection cannot overwrite the last valid state.
            trial_obj = float("nan")
            rejected_reason = None
            inner_failed = False
            try:
                trial_pi = _mixing_mstep(tau.sum(axis=0), min_pi)
                trial_betas = [b.copy() for b in betas]
                trial_extras = deepcopy(extras)
                for k, comp in enumerate(components):
                    diagnostics: Dict[str, Any] = {}
                    trial_betas[k], trial_extras[k] = mstep_component(
                        X=X, y=y, tau_k=tau[:, k].copy(), comp=comp,
                        beta_k=trial_betas[k], extra_k=trial_extras[k],
                        offset=offset_use, inner_iter=inner_mstep_iter,
                        diagnostics=diagnostics,
                    )
                    inner_failed |= bool(diagnostics.get("rejected", False))
                trial_ll, trial_obj, trial_tau = _penalized_objective(
                    y, X, components, trial_pi, trial_betas, trial_extras, offset=offset_use
                )
                if not (
                    np.isfinite(trial_ll) and np.isfinite(trial_obj)
                    and _finite_state(trial_pi, trial_betas, trial_extras, trial_tau,
                                      n=n, p=p, K=K, min_pi=min_pi)
                ):
                    rejected_reason = "rejected_nonfinite"
                elif trial_obj < obj_pen:
                    rejected_reason = "rejected_decrease"
            except Exception as exc:
                rejected_reason = "step_error"
                last_error = str(exc)

            history["step_obj"].append(float(trial_obj))
            history["step_accepted"].append(float(rejected_reason is None))
            if rejected_reason is None:
                pi, betas, extras = trial_pi, trial_betas, trial_extras
                ll_obs, obj_pen, tau = trial_ll, trial_obj, trial_tau
                final_diagnostic = None
            history["loglik"].append(ll_obs)
            history["obj"].append(obj_pen)

            if rejected_reason is not None:
                reason = rejected_reason
                break

            rel = abs(history["obj"][-1] - history["obj"][-2]) / (1.0 + abs(history["obj"][-2]))
            if verbose:
                print(
                    f"[start {s+1}/{n_starts}] iter {t+1:03d} "
                    f"| loglik={ll_obs:.6f} | obj={obj_pen:.6f} | rel={rel:.3e}"
                )

            if stopper.update(obj_pen, allow_convergence=not inner_failed):
                converged = stopper.converged
                reason = stopper.reason
                if strict_stationarity:
                    final_diagnostic = _stationarity_diagnostics(
                        y, X, components, pi, betas, extras, tau, offset_use, min_pi, diagnostic_tol)
                    converged = bool(final_diagnostic["stationarity_passed"][0])
                    if converged:
                        reason = "converged"
                    elif not final_diagnostic["stationarity_complete"][0]:
                        reason = "stationarity_incomplete"
                    else:
                        reason = "not_stationary"
                        if rel > 0 and not inner_failed and t + 1 < max_iter:
                            continue
                break

        if joint_polish and not converged:
            from mixglm.em.observed_polish import polish_observed

            def certify(candidate_pi, candidate_betas, candidate_extras):
                _, _, candidate_tau = _penalized_objective(
                    y, X, components, candidate_pi, candidate_betas, candidate_extras, offset=offset_use)
                check = _stationarity_diagnostics(y, X, components, candidate_pi, candidate_betas,
                    candidate_extras, candidate_tau, offset_use, min_pi, diagnostic_tol)
                return bool(check["stationarity_passed"][0])

            try:
                (pp, pb, pe), polish_info = polish_observed(y=y, X=X, components=components,
                    pi=pi, betas=betas, extras=extras, offset=offset_use, min_pi=min_pi,
                    tolerance=diagnostic_tol, max_iter=polish_max_iter, certify=certify)
                pl, po, pt = _penalized_objective(y, X, components, pp, pb, pe, offset=offset_use)
                accepted = bool(np.isfinite(po) and po >= obj_pen and
                    _finite_state(pp, pb, pe, pt, n=n, p=p, K=K, min_pi=min_pi))
                if accepted:
                    pi, betas, extras, tau, ll_obs, obj_pen = pp, pb, pe, pt, pl, po
                    final_diagnostic = None
                history["step_obj"].append(float(po))
                history["step_accepted"].append(float(accepted))
                history["obj"].append(obj_pen)
                history["loglik"].append(ll_obs)
                history["polish_accepted"] = [float(accepted)]
                history.update({"polish_" + key: [float(value)] for key, value in polish_info.items()})
            except (NotImplementedError, ValueError, FloatingPointError, OverflowError):
                history["polish_accepted"] = [0.]

        if final_diagnostic is None:
            final_diagnostic = _stationarity_diagnostics(
                y, X, components, pi, betas, extras, tau, offset_use, min_pi, diagnostic_tol)
        if joint_polish:
            converged = bool(final_diagnostic["stationarity_passed"][0])
            reason = "converged" if converged else "not_stationary"
        history.update(final_diagnostic)
        history["stationarity_required"] = [float(strict_stationarity)]

        # ----- IC -----
        extra_cnt = sum(comp.family.num_extra_params() for comp in components)

        beta_pcount = 0
        for k, comp in enumerate(components):
            mask = np.ones(p, dtype=bool) if comp.coef_mask is None else np.asarray(comp.coef_mask, dtype=bool)
            sparse = comp.penalty.lam > 0 and not comp.penalty.is_smooth()
            if sparse:
                beta_pcount += int(mask[0]) + int(np.sum(mask[1:] & (np.abs(betas[k][1:]) > 1e-5)))
            else:
                # Ridge retains all free coefficients; this is nominal, not trace df.
                beta_pcount += int(np.sum(mask))

        pcount = (K - 1) + beta_pcount + extra_cnt

        aic = -2.0 * ll_obs + 2.0 * pcount
        bic = -2.0 * ll_obs + float(np.log(n)) * pcount

        icl_val = None
        if compute_icl:
            eps = 1e-15
            ent = float(np.sum(tau * np.log(np.clip(tau, eps, 1.0))))
            icl_val = float(bic - 2.0 * ent)

        res = MixtureGLMResult(
            converged=converged,
            n_iter=len(history["obj"]) - 1,
            loglik=float(ll_obs),
            bic=float(bic),
            aic=float(aic),
            icl=float(icl_val) if icl_val is not None else None,
            pi=pi.copy(),
            betas=[b.copy() for b in betas],
            extras=deepcopy(extras),
            responsibilities=tau.copy(),
            history=history,
        )

        for key, value in zip(start_history, (
            obj_pen, ll_obs, float(converged), 1.0, float(res.n_iter), START_STATUS_CODES[reason],
            final_diagnostic["stationarity_residual"][0],
            final_diagnostic["stationarity_complete"][0],
            final_diagnostic["stationarity_passed"][0],
        )):
            start_history[key].append(float(value))
        key = (bool(converged), float(obj_pen))
        if best is None or key > best_key:
            best_key = key
            best = res
            selected_start = s

    if best is None:
        raise RuntimeError("fit_pem failed: no finite admissible start." +
                           (f" Last error: {last_error}" if last_error else ""))

    best.history.update(start_history)
    best.history["selected_start"] = [float(selected_start)]
    return best
