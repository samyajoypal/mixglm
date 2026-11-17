"""Optional fixed-coordinate penalties; intentionally not registered by default."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mixglm.penalties.base import Array, BasePenalty


def _finite_array(values, name: str) -> Array:
    try:
        if np.iscomplexobj(values):
            raise ValueError("Complex values are not supported.")
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers.")
    return array


def _finite_scalar(value, name: str) -> float:
    array = _finite_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    return float(array)


@dataclass(frozen=True)
class WeightedLassoPenalty(BasePenalty):
    """Lasso on a slope-only vector: ``lam * sum(weights * abs(beta))``.

    ``lam`` is finite and nonnegative. ``weights`` is a 1D sequence of
    strictly positive finite coordinate scales, copied into an immutable
    tuple. Every method requires a finite 1D beta of the same length. An
    empty tuple supports an intercept-only model's empty slope vector.

    The caller excludes the intercept, as the existing M-step does. There
    are no data-dependent updates: choose weights on the fitted predictor
    scale once and keep them fixed across EM iterations and the lambda path.
    Construct a new penalty with the same weights for each lambda candidate.
    """

    lam: float = field()
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lam", _finite_scalar(self.lam, "lam"))
        super().__post_init__()
        weights = _finite_array(self.weights, "weights")
        if weights.ndim != 1:
            raise ValueError("weights must be a 1D slope-coordinate vector.")
        if np.any(weights <= 0.0):
            raise ValueError("weights must be strictly positive.")
        object.__setattr__(self, "weights", tuple(float(w) for w in weights))

    @property
    def name(self) -> str:
        return "weighted_lasso"

    def _as1d(self, beta: Array) -> Array:
        b = _finite_array(beta, "beta")
        if b.ndim != 1 or b.shape != (len(self.weights),):
            raise ValueError(
                f"beta must be a 1D slope vector of length {len(self.weights)}; "
                f"got shape {b.shape}."
            )
        return b

    def value(self, beta: Array) -> float:
        b = self._as1d(beta)
        if self.lam == 0.0:
            return 0.0
        return float(self.lam * np.sum(np.asarray(self.weights) * np.abs(b)))

    def grad(self, beta: Array) -> Array:
        """Return the subgradient choosing zero at zero; prefer prox to optimize."""
        b = self._as1d(beta)
        if self.lam == 0.0:
            return np.zeros_like(b)
        return self.lam * (np.asarray(self.weights) * np.sign(b))

    def prox(self, beta: Array, step: float) -> Array:
        """Soft-threshold coordinate j at ``step * lam * weights[j]``."""
        b = self._as1d(beta)
        step = _finite_scalar(step, "step")
        if step < 0.0:
            raise ValueError("step must be nonnegative.")
        if self.lam == 0.0 or step == 0.0:
            return b.copy()
        threshold = step * self.lam * np.asarray(self.weights)
        return np.sign(b) * np.maximum(np.abs(b) - threshold, 0.0)

    def is_smooth(self) -> bool:
        return False


def fixed_pilot_score_weights(
    scores: Array, responsibilities: Array, *, floor: float = 1e-8
) -> Array:
    """Return floored RMS slope-score weights for one fixed pilot component.

    ``scores`` has shape (n, p), with n > 0 and no intercept column, and
    contains unweighted per-observation component slope scores.
    ``responsibilities`` has shape (n,) with finite entries in [0, 1].
    The result has shape (p,) and equals, coordinate-wise::

        maximum(floor, sqrt(mean(responsibilities[:, None] * scores**2, axis=0)))

    The floor is a finite, strictly positive lower bound on the returned
    weights (not on squared weights). Zero scores or zero component mass
    therefore return the floor. Empty slope columns produce an empty array.
    The denominator is n, not sum(responsibilities); responsibilities enter
    linearly, not squared, and scores are not centered.

    This is a complete-data empirical score second moment, not observed
    Louis information. It is a sensitivity scaling choice, not a theorem of
    equal selection probability. Only weights are returned: the caller must
    record raw second moments, pre-floor scales, floored coordinates, the
    chosen floor, and pilot provenance as diagnostics. Compute once on the
    same predictor scale as the fit, then hold scales fixed across EM and the
    entire lambda path. Do not recompute from each iteration or candidate.
    """
    floor = _finite_scalar(floor, "floor")
    if floor <= 0.0:
        raise ValueError("floor must be strictly positive.")
    scores = _finite_array(scores, "scores")
    tau = _finite_array(responsibilities, "responsibilities")
    if scores.ndim != 2 or scores.shape[0] == 0:
        raise ValueError("scores must have shape (n, p) with n > 0.")
    if tau.ndim != 1 or tau.shape != (scores.shape[0],):
        raise ValueError("responsibilities must have shape (n,) matching scores.")
    if np.any((tau < 0.0) | (tau > 1.0)):
        raise ValueError("responsibilities must lie in [0, 1].")

    # Scale before squaring to avoid overflow for large finite pilot scores.
    weighted = np.abs(scores) * np.sqrt(tau)[:, None]
    scale = np.max(weighted, axis=0)
    normalized = weighted / np.where(scale > 0.0, scale, 1.0)
    raw_weights = scale * np.sqrt(np.mean(normalized**2, axis=0))
    return np.maximum(raw_weights, floor)
