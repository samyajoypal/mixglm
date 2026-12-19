"""Deterministic, interpretable predictor bases for revision experiments.

Runner API (no responses, truth, or test design enter basis selection)::

    basis = fit_design_basis(X_train, names)
    X_fit = basis.transform(X_train)
    X_eval = basis.transform(X_test)
    metadata = basis.to_metadata()
    beta_fit = basis.map_coefficients(beta_input)  # last axis is predictors
    evaluation_only = basis.truth_report(beta_input, X=X_test)

Fit any Standardizer on X_fit only. Preserve the full input arrays and truth;
transform() returns a copy, and map_coefficients() never zero-pads exclusions.

Prefer a fixed population stage BEFORE simulation when the covariate population
is known: population = fit_design_basis(X_population, names, scope="calibration").
Simulate from population.transform(X_population) and its mapped coefficients,
retaining the originals and population.to_metadata() in a NEW frozen manifest.
Then fit the training basis on population.transform(X_train), using
population.retained_names and original_indices=population.retained_original_indices.
canonicalize_calibration() provides this population view without modifying a
calibration, generator, archive, or existing cache. Calibration here means the
entire empirical covariate population, NOT an empirical train/test union.

Original support is not identifiable in an aliased parameterization. Population
canonical support is a new, explicitly named estimand, not recovered original
support. Additional training exclusions (and retained coordinates confounded
with them) are unavailable, not true zeros. Test violations of training aliases
are extrapolation-unidentifiable even when a particular truth cancels their
net effect. Numerical aliases preserve predictors only to reported roundoff;
bitwise equality is not promised for floating-point matrix products.
Numerically estimated alias coefficients carry a sensitivity error budget.
Support/identifiability entries unresolved within that budget are None, never
invented active effects or true zeros. No coefficient is thresholded away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json

import numpy as np


DEFAULT_CONSTANT_RTOL = 64 * np.finfo(float).eps
DEFAULT_RANK_RTOL = 64 * np.finfo(float).eps
SCHEMA_VERSION = 2


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers.")
    return np.asarray(array, dtype=np.float64)


def _design(value, p=None):
    X = _real_array(value, "X")
    if X.ndim != 2 or X.shape[1] == 0 or (p is not None and X.shape[1] != p):
        raise ValueError("X must be a two-dimensional design with the fitted column count.")
    if not np.all(X[:, 0] == 1.0):
        raise ValueError("The first column must be an exact unit intercept.")
    return X


def _readonly(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _fingerprint(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _condition(singular, rank, columns):
    if rank < columns or len(singular) < columns or singular[-1] == 0:
        return None  # JSON-safe representation of infinite/rank-deficient condition.
    value = float(singular[0] / singular[-1])
    return value if np.isfinite(value) else None


def _mapped_support(beta, mapped, mapping, uncertainty):
    """Tri-state support without rounding away any small genuine coefficient."""
    propagated = np.abs(beta) @ uncertainty.T
    arithmetic = (beta.shape[-1] * np.finfo(float).eps) * (np.abs(beta) @ np.abs(mapping).T)
    budget = propagated + arithmetic
    support = (mapped != 0.0).astype(object)
    active_products = (beta != 0.0) @ (mapping != 0.0).T
    active_uncertainty = (beta != 0.0) @ (uncertainty != 0.0).T
    unresolved = (np.abs(mapped) <= budget) & ((budget > 0.0) | active_products | active_uncertainty)
    flat_support = support.reshape(-1, mapped.shape[-1])
    flat_beta = beta.reshape(-1, beta.shape[-1])
    flat_uncertainty = active_uncertainty.reshape(-1, mapped.shape[-1])
    for row, column in np.argwhere(unresolved.reshape(-1, mapped.shape[-1])):
        if flat_uncertainty[row, column]:
            flat_support[row, column] = None
        else:
            # An exact structural map permits an exact support decision even
            # when floating-point summation cancels or underflows. This is not
            # a tolerance-based zero test on the original coefficients.
            total = sum((Fraction(float(b)) * Fraction(float(c))
                         for b, c in zip(flat_beta[row], mapping[column]) if b != 0 and c != 0),
                        Fraction(0))
            flat_support[row, column] = total != 0
    return support, budget


def _exact_affine_relation(x, y, intercept, slope):
    """Certify the represented floats, not equality after rounded arithmetic."""
    a, b = Fraction(float(intercept)), Fraction(float(slope))
    return all(Fraction(float(yi)) == a + b * Fraction(float(xi)) for xi, yi in zip(x, y))


def _alias_error_budget(design, target, weights, columns, j, centers, scales, norms, rank_rtol):
    """Sensitivity of normalized alias solve, converted to raw coefficient units."""
    discrepancy = np.abs(target - design @ weights)
    discrepancy += 64 * np.finfo(float).eps * (
        np.abs(target) + np.abs(design) @ np.abs(weights))
    uncertainty = np.abs(np.linalg.pinv(design, rcond=rank_rtol)) @ discrepancy
    uncertainty *= norms[j] * scales[j] / (norms[columns] * scales[columns])
    uncertainty[0] += uncertainty[1:] @ np.abs(centers[columns[1:]])
    return uncertainty


@dataclass(frozen=True)
class DesignBasis:
    """Original-column subset and X_input = X_retained @ coefficient_map.

    The relation holds on the fit design within recorded numerical error. Input
    column order breaks ties; original_indices are provenance labels only.
    Coefficients may have arbitrary leading dimensions, including (components,p).
    No fitted state is changed by transform(), truth_report(), or metadata reads.
    """

    feature_names: tuple[str, ...]
    original_indices: tuple[int, ...]
    retained_indices: tuple[int, ...]
    excluded_indices: tuple[int, ...]
    coefficient_map: np.ndarray = field(repr=False, compare=False)
    scope: str
    _metadata_json: str = field(repr=False)

    @property
    def retained_names(self):
        return tuple(self.feature_names[j] for j in self.retained_indices)

    @property
    def retained_original_indices(self):
        return tuple(self.original_indices[j] for j in self.retained_indices)

    @property
    def transform_fingerprint(self):
        return self.to_metadata()["transform_fingerprint"]

    @property
    def rank(self):
        return len(self.retained_indices)

    def transform(self, X):
        """Select raw columns without standardization, estimation, or mutation."""
        X = _design(X, len(self.feature_names))
        return X[:, self.retained_indices].copy()

    def map_coefficients(self, beta):
        """Map input coefficients to retained coordinates; never infer support."""
        beta = _real_array(beta, "beta")
        if beta.ndim < 1 or beta.shape[-1] != len(self.feature_names):
            raise ValueError("beta's last axis must match the full input column count.")
        result = beta @ self.coefficient_map.T
        if not np.all(np.isfinite(result)):
            raise ValueError("Coefficient mapping overflowed.")
        return result

    def to_metadata(self):
        """Fresh JSON-safe provenance, including the full coefficient map."""
        return json.loads(self._metadata_json)

    def truth_report(self, beta, X=None):
        """Evaluation-only support availability and optional extrapolation audit.

        X may be test data but cannot modify the basis. Always compare test
        predictions with the original full truth, not just its training mapping.
        Report arrays follow beta's leading dimensions. Null input-support entries
        are unavailable coordinates, including retained members of aliases.
        Null mapped-support/identifiability entries mean numerically unresolved,
        not zero/nonidentifiable. Raw coefficients are never thresholded.
        """
        beta = _real_array(beta, "beta")
        mapped = self.map_coefficients(beta)
        metadata = self.to_metadata()
        identifiable = np.asarray(metadata["input_coordinate_identifiable"], dtype=object)
        available = identifiable == True
        support = beta != 0.0
        available_support = support.astype(object)
        available_support[..., ~available] = None
        mapped_support, mapped_budget = _mapped_support(
            beta, mapped, self.coefficient_map, np.asarray(metadata["coefficient_map_error_budget"]))
        errors = np.asarray(metadata["training_reconstruction_max_abs_by_column"])
        report = {
            "scope": self.scope,
            "transform_fingerprint": self.transform_fingerprint,
            "original_beta": beta.tolist(),
            "mapped_beta": mapped.tolist(),
            "original_slope_support": support[..., 1:].tolist(),
            "available_input_slope_support": available_support[..., 1:].tolist(),
            "mapped_slope_support": mapped_support[..., 1:].tolist(),
            "mapped_coefficient_error_budget": mapped_budget.tolist(),
            "mapped_support_recovery_available": bool(np.all(mapped_support[..., 1:] != None)),
            "input_coordinate_identifiable": identifiable.tolist(),
            "input_coordinate_numerically_ambiguous": metadata["input_coordinate_numerically_ambiguous"],
            "original_support_recovery_available": not bool(self.excluded_indices),
            "unavailable_original_indices": [self.original_indices[j]
                                             for j in np.flatnonzero(~available)],
            "excluded_active": support[..., list(self.excluded_indices)].tolist(),
            "excluded_indices": list(self.excluded_indices),
            "training_linear_predictor_error_bound": (np.abs(beta) @ errors).tolist(),
            "support_interpretation": "Mapped support describes the chosen basis only; "
                "excluded active truth and confounded retained coordinates are unavailable, "
                "not true zeros. None in mapped support or identifiability means numerically "
                "unresolved, not zero/nonidentifiable. Original support recovery is disallowed when aliased.",
        }
        if X is not None:
            X = _design(X, len(self.feature_names))
            reconstructed = self.transform(X) @ self.coefficient_map
            residual = X - reconstructed
            error = np.max(np.abs(residual), axis=0, initial=0.0)
            magnitude = np.maximum(1.0, np.maximum(
                np.max(np.abs(X), axis=0, initial=0.0),
                np.max(np.abs(reconstructed), axis=0, initial=0.0)))
            cutoff = errors + metadata["constant_rtol"] * magnitude
            changed = error > cutoff
            # Structural ambiguity and the actual truth's prediction gap differ:
            # active alias contributions can cancel without making them estimable.
            flat_beta = beta.reshape(-1, beta.shape[-1])
            gap = residual @ flat_beta.T
            gap_max = np.max(np.abs(gap), axis=0, initial=0.0).reshape(beta.shape[:-1])
            report["evaluation"] = {
                "alias_violations_indices": np.flatnonzero(changed).tolist(),
                "alias_violations_original_indices": [self.original_indices[j]
                                                       for j in np.flatnonzero(changed)],
                "extrapolation_unidentifiable": bool(np.any(changed)),
                "active_extrapolation_unidentifiable": np.any(support & changed, axis=-1).tolist(),
                "linear_predictor_max_abs_error": gap_max.tolist(),
                "reconstruction_max_abs_by_column": error.tolist(),
                "reconstruction_tolerance_by_column": cutoff.tolist(),
            }
        return report


def fit_design_basis(X, feature_names, *, scope="training", original_indices=None,
                     constant_rtol=DEFAULT_CONSTANT_RTOL, rank_rtol=DEFAULT_RANK_RTOL):
    """Retain intercept and earliest independent input columns, using X alone.

    Constants use range <= constant_rtol * max(1, max(abs(column))), NOT std.
    Other columns are first-row-centered, range-scaled and unit-norm-scaled
    for rank decisions only. Greedy unpivoted, twice-reorthogonalized QR keeps
    original order; each candidate is accepted iff its small R matrix has
    sigma_min > rank_rtol * sigma_max. This narrow machine-precision tolerance
    is not a collinearity/feature-selection cutoff. Raw retained columns are
    unchanged. The intercept must be the first, exact unit column.

    scope='calibration' is a declaration by the caller that X is the specified
    population design, not permission to inspect test data during fitting.
    """
    X = _design(X)
    n, p = X.shape
    if n == 0:
        raise ValueError("The fit design must have at least one row.")
    names = tuple(feature_names)
    if len(names) != p or any(not isinstance(v, str) or not v for v in names):
        raise ValueError("feature_names must contain one nonempty string per column.")
    if len(set(names)) != p:
        raise ValueError("feature_names must be unique.")
    if scope not in ("training", "calibration"):
        raise ValueError("scope must be 'training' or 'calibration'.")
    for name, value in (("constant_rtol", constant_rtol), ("rank_rtol", rank_rtol)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be a finite relative tolerance between zero and one.")
    if original_indices is None:
        original_indices = tuple(range(p))
    else:
        original_indices = tuple(original_indices)
        if (len(original_indices) != p or len(set(original_indices)) != p
                or any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer))
                       or j < 0 for j in original_indices)):
            raise ValueError("original_indices must be distinct nonnegative integer labels.")
    original_indices = tuple(map(int, original_indices))
    spans = np.ptp(X, axis=0)
    cutoffs = constant_rtol * np.maximum(1.0, np.max(np.abs(X), axis=0))
    constant = spans <= cutoffs
    constant[0] = False
    centers = X[0].copy()
    centers[0] = 0.0
    scales = np.where(constant | (np.arange(p) == 0), 1.0, spans)
    scaled = (X - centers) / scales
    scaled[:, constant] = 0.0
    norms = np.linalg.norm(scaled, axis=0)
    norms[constant] = 1.0
    normalized = scaled / norms
    if not np.all(np.isfinite(normalized)):
        raise ValueError("Design range scaling overflowed; rescale the input units first.")

    retained, excluded, reasons = [0], [], {}
    Q = np.zeros((n, min(n, p)))
    Q[:, 0] = normalized[:, 0]
    R = np.ones((1, 1))
    # Relations are stored in input positions until the final subset is known.
    relations = np.eye(p)
    relation_uncertainty = np.zeros((p, p))
    thresholds = np.zeros(p)
    for j in range(1, p):
        if constant[j]:
            reasons[j] = "constant_exact" if spans[j] == 0 else "constant_roundoff"
            relations[:, j] = 0.0
            relations[0, j] = X[0, j]
            excluded.append(j)
            continue
        k = len(retained)
        projection = Q[:, :k].T @ normalized[:, j]
        residual = normalized[:, j] - Q[:, :k] @ projection
        correction = Q[:, :k].T @ residual
        residual -= Q[:, :k] @ correction
        projection += correction
        residual_norm = np.linalg.norm(residual)
        candidate = np.zeros((k + 1, k + 1))
        candidate[:k, :k] = R
        candidate[:k, k] = projection
        candidate[k, k] = residual_norm
        singular = np.linalg.svd(candidate, compute_uv=False)
        thresholds[j] = rank_rtol * singular[0]
        if k < n and singular[-1] > thresholds[j]:
            retained.append(j)
            Q[:, k] = residual / residual_norm
            R = candidate
            continue
        excluded.append(j)
        relations[:, j] = 0.0
        reasons[j] = "linear_alias"
        # Preserve exact duplicate/affine maps instead of dense least-squares
        # noise, which would create artificial tiny nonzero truth coefficients.
        for previous in retained[1:]:
            if np.array_equal(X[:, previous], X[:, j]):
                relations[previous, j] = 1.0
                reasons[j] = "duplicate_exact"
                break
            lo, hi = np.argmin(X[:, previous]), np.argmax(X[:, previous])
            slope = (X[hi, j] - X[lo, j]) / spans[previous]
            intercept = X[lo, j] - slope * X[lo, previous]
            remainder = (X[:, j] - (intercept + slope * X[:, previous])) / scales[j] / norms[j]
            if np.linalg.norm(remainder) <= 2 * thresholds[j]:
                relations[previous, j] = slope
                relations[0, j] = intercept
                reasons[j] = "affine_alias"
                if not _exact_affine_relation(X[:, previous], X[:, j], intercept, slope):
                    columns = [0, previous]
                    weights = np.array([
                        (intercept + slope * centers[previous] - centers[j]) * norms[0],
                        slope * scales[previous] * norms[previous],
                    ]) / (scales[j] * norms[j])
                    relation_uncertainty[columns, j] = _alias_error_budget(
                        normalized[:, columns], normalized[:, j], weights, columns, j,
                        centers, scales, norms, rank_rtol)
                break
        else:
            design = normalized[:, retained]
            weights = np.linalg.lstsq(design, normalized[:, j],
                                      rcond=rank_rtol)[0]
            # Propagate the actual residual and a floating-point backward-error
            # allowance through the solve, in normalized units. Tiny coefficients
            # caused by large original units therefore remain distinguishable
            # from tiny, unresolved contributions to the linear predictor.
            uncertainty = _alias_error_budget(
                design, normalized[:, j], weights, retained, j, centers, scales, norms, rank_rtol)
            weights *= norms[j] / norms[retained]
            raw = weights * scales[j] / scales[retained]
            raw[0] += centers[j] - raw[1:] @ centers[retained[1:]]
            relations[retained, j] = raw
            relation_uncertainty[retained, j] = uncertainty

    retained = tuple(retained)
    excluded = tuple(excluded)
    mapping = relations[list(retained)]
    mapping_uncertainty = relation_uncertainty[list(retained)]
    reconstruction = X[:, retained] @ mapping
    errors = np.max(np.abs(X - reconstruction), axis=0)
    # Fail closed if numerical mapping cannot reproduce the fitting design.
    bounds = cutoffs + 4 * rank_rtol * np.maximum(1, spans) * np.sqrt(n * p)
    if np.any(errors > bounds) or not np.all(np.isfinite(mapping)):
        raise ValueError("Numerical alias mapping failed to preserve the fitting design.")
    basis_singular = np.linalg.svd(normalized[:, retained], compute_uv=False)
    rank = int(np.sum(basis_singular > rank_rtol * basis_singular[0]))
    if rank != len(retained):
        raise ValueError("Selected basis failed its independent-column rank check.")
    input_singular = np.linalg.svd(normalized, compute_uv=False)
    input_rank = int(np.sum(input_singular > rank_rtol * input_singular[0]))
    raw_singular = np.linalg.svd(X[:, retained], compute_uv=False)
    identifiable = np.full(p, True, dtype=object)
    identifiable[list(excluded)] = False
    for j in excluded:
        resolved_nonzero = np.abs(mapping[:, j]) > mapping_uncertainty[:, j]
        ambiguous = (~resolved_nonzero) & (mapping_uncertainty[:, j] > 0.0)
        identifiable[np.asarray(retained)[resolved_nonzero]] = False
        for index in np.asarray(retained)[ambiguous]:
            if identifiable[index] is not False:
                identifiable[index] = None
    transform = {
        "schema_version": SCHEMA_VERSION, "scope": scope,
        "feature_names": list(names), "original_indices": list(original_indices),
        "retained_indices": list(retained), "coefficient_map": mapping.tolist(),
        "coefficient_map_error_budget": mapping_uncertainty.tolist(),
        "constant_rtol": float(constant_rtol), "rank_rtol": float(rank_rtol),
        "algorithm": "original-order reorthogonalized QR; candidate R singular-value rank",
    }
    metadata = {
        **transform, "transform_fingerprint": _fingerprint(transform),
        "fit_design_sha256": hashlib.sha256(np.asarray(X, dtype="<f8").tobytes()).hexdigest(),
        "decision_uses": "training covariates only" if scope == "training"
                         else "declared complete calibration covariate population",
        "n_fit": n, "input_columns": p, "columns": len(retained), "rank": rank,
        "full_rank": True, "input_rank": input_rank,
        "retained_names": [names[j] for j in retained],
        "retained_original_indices": [original_indices[j] for j in retained],
        "excluded_indices": list(excluded), "excluded_names": [names[j] for j in excluded],
        "excluded_original_indices": [original_indices[j] for j in excluded],
        "excluded": [{"index": j, "original_index": original_indices[j], "name": names[j],
                      "reason": reasons[j], "range": float(spans[j]),
                      "constant_tolerance": float(cutoffs[j]),
                      "rank_tolerance": float(thresholds[j]),
                      "retained_coefficients": mapping[:, j].tolist(),
                      "coefficient_error_budget": mapping_uncertainty[:, j].tolist(),
                      "coefficient_map_certified_exact": bool(np.all(mapping_uncertainty[:, j] == 0.0)
                                                               and reasons[j] != "constant_roundoff"),
                      "training_reconstruction_max_abs": float(errors[j]),
                      "training_relation_exact": bool(errors[j] == 0.0)} for j in excluded],
        "constant_tolerance_by_column": cutoffs.tolist(),
        "rank_tolerance": float(rank_rtol * basis_singular[0]),
        "input_rank_tolerance": float(rank_rtol * input_singular[0]),
        "basis_singular_values_normalized": basis_singular.tolist(),
        "input_singular_values_normalized": input_singular.tolist(),
        "condition_number_normalized": _condition(basis_singular, rank, len(retained)),
        "condition_number_raw": _condition(raw_singular, rank, len(retained)),
        "input_condition_number_normalized": _condition(input_singular, input_rank, p),
        "condition_null_meaning": "Rank deficient or nonfinite condition number.",
        "training_reconstruction_max_abs_by_column": errors.tolist(),
        "training_reconstruction_tolerance_by_column": bounds.tolist(),
        "input_coordinate_identifiable": identifiable.tolist(),
        "input_coordinate_numerically_ambiguous": [value is None for value in identifiable],
        "numerical_support_policy": "No coefficient thresholding. Estimated linear-alias maps use "
            "abs(pinv(normalized_basis)) times (absolute residual + 64*eps backward-error allowance), "
            "converted to raw coefficient units. This is a numerical sensitivity budget, not a "
            "statistical confidence interval. Unresolved support/identifiability is null, never zero/false. "
            "Affine maps are exact only after rational verification against every input row. "
            "Support under exact maps uses exact rational arithmetic if floating-point cancellation occurs.",
        "qualification": "Design rank is not mixture identification. Raw data/truth must "
                         "be retained. Numerical alias maps are training-domain relations, "
                         "not guarantees of test extrapolation or original support recovery.",
    }
    return DesignBasis(names, original_indices, retained, excluded, _readonly(mapping), scope,
                       json.dumps(metadata, sort_keys=True, allow_nan=False))


def canonicalize_calibration(calibration):
    """Return a population view and original copies, without archive/cache writes.

    Accepts load_calibration()'s X, beta, feature_names and optional keep_idx.
    This is deliberately NOT a replacement generator calibration dictionary:
    its fields explicitly separate canonical and original truth. Freeze metadata
    in a new simulation protocol before drawing rows. Historical archive
    likelihood checks continue to use the untouched original calibration.
    """
    basis = fit_design_basis(calibration["X"], calibration["feature_names"],
                             scope="calibration", original_indices=calibration.get("keep_idx"))
    return {
        "basis": basis,
        "X_canonical": basis.transform(calibration["X"]),
        "beta_canonical": basis.map_coefficients(calibration["beta"]),
        "feature_names_canonical": np.asarray(basis.retained_names),
        "X_original": np.asarray(calibration["X"]).copy(),
        "beta_original": np.asarray(calibration["beta"]).copy(),
        "feature_names_original": np.asarray(calibration["feature_names"]).copy(),
        "metadata": basis.to_metadata(),
        "truth": basis.truth_report(calibration["beta"]),
    }
