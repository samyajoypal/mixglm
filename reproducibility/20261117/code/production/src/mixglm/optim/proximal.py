# src/mixglm/optim/proximal.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np

from mixglm.optim.finite_diff import finite_diff_grad

Array = np.ndarray


@dataclass
class ProxGradResult:
    x: Array
    n_iter: int
    converged: bool
    obj: float
    step: float
    status: str = "unknown"


def prox_grad(
    *,
    x0: Array,
    smooth_obj: Callable[[Array], float],
    penalty_value: Callable[[Array], float],
    prox: Callable[[Array, float], Array],
    grad: Optional[Callable[[Array], Array]] = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    step0: float = 1e-2,
    backtrack_max: int = 25,
    fd_eps: float = 1e-6,
    stationarity: Optional[Callable[[Array, Array], float]] = None,
) -> ProxGradResult:
    """
    Proximal gradient descent with simple backtracking line search for composite objective:
        minimize F(x) = f(x) + P(x)
    where:
        f: smooth (we can provide grad or estimate via finite differences)
        P: possibly non-smooth, handled via proximal operator.

    Parameters
    ----------
    x0 : starting point (p,)
    smooth_obj : f(x)
    penalty_value : P(x)
    prox : proximal operator prox_{step*P}
    grad : optional gradient of f(x). If None, uses finite differences.
    stationarity : optional absolute first-order residual at (x, gradient).
        Otherwise use a unit-step proximal mapping, independently of the
        line-search step. Small objective change alone is not convergence.
        FD gradients are optimization aids, not analytic KKT certificates.
    """
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1:
        raise ValueError("x0 must be 1D.")
    if np.any(~np.isfinite(x)):
        raise ValueError("x0 contains non-finite values.")

    step = float(step0)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step0 must be finite and positive.")
    if max_iter < 1 or backtrack_max < 0:
        raise ValueError("max_iter must be positive and backtrack_max nonnegative.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")

    def gradient(z):
        return np.asarray(grad(z) if grad is not None else
                          finite_diff_grad(smooth_obj, z, eps=fd_eps), dtype=float)

    def stationary(z, g):
        if g.shape != z.shape or not np.all(np.isfinite(g)):
            return False
        try:
            if stationarity is not None:
                try:
                    residual = stationarity(z, g)
                    return bool(np.isfinite(residual) and residual <= tol)
                except NotImplementedError:
                    pass
            # A gradient subtraction lost to rounding is not evidence of KKT.
            if np.any((z - g == z) & (g != 0.0)):
                return False
            mapped = np.asarray(prox(z - g, 1.0), dtype=float)
            return bool(mapped.shape == z.shape and np.all(np.isfinite(mapped))
                        and np.linalg.norm(mapped - z, ord=np.inf) <= tol)
        except (ValueError, FloatingPointError, OverflowError):
            return False

    def F(z: Array) -> float:
        if not np.all(np.isfinite(z)):
            return float("inf")
        try:
            return float(smooth_obj(z) + penalty_value(z))
        except (ValueError, FloatingPointError, OverflowError):
            return float("inf")

    obj_old = F(x)
    if not np.isfinite(obj_old):
        return ProxGradResult(x=x, n_iter=0, converged=False, obj=obj_old,
                              step=step, status="invalid_initial_objective")
    converged = False

    for it in range(1, max_iter + 1):
        try:
            g = gradient(x)
        except (ValueError, FloatingPointError, OverflowError):
            g = np.full_like(x, np.nan)
        if g.shape != x.shape or not np.all(np.isfinite(g)):
            return ProxGradResult(x=x, n_iter=it, converged=False, obj=obj_old,
                                  step=step, status="nonfinite_gradient")

        accepted = False
        for bt in range(backtrack_max + 1):
            try:
                x_try = np.asarray(prox(x - step * g, step), dtype=float)
                obj_try = F(x_try) if x_try.shape == x.shape else float("inf")
            except (ValueError, FloatingPointError, OverflowError):
                obj_try = float("inf")
            stationary_tie = False
            if np.isfinite(obj_try) and obj_try == obj_old:
                # Equal objective alone can be an overshoot or a rounded-away step.
                stationary_tie = stationary(x, g)
            if np.isfinite(obj_try) and (obj_try < obj_old or stationary_tie):
                accepted = True
                break
            if bt < backtrack_max:
                step *= 0.5
        if not accepted:
            return ProxGradResult(x=x, n_iter=it, converged=False, obj=obj_old,
                                  step=step, status="line_search_failed")

        rel = abs(obj_old - obj_try) / (1.0 + abs(obj_old))
        x = x_try
        obj_old = obj_try

        if rel < tol:
            try:
                converged = stationary(x, gradient(x))
            except (ValueError, FloatingPointError, OverflowError):
                converged = False
            if converged:
                return ProxGradResult(x=x, n_iter=it, converged=True, obj=obj_old,
                                      step=step, status="converged")

    return ProxGradResult(x=x, n_iter=max_iter, converged=converged, obj=obj_old,
                          step=step, status="max_iter")
