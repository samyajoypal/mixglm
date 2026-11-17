"""Moderate RAND-inspired count experiments, not a fitted-model bootstrap.

The empirical covariate population and two response summaries define the DGM.
No mixture fit, selected support, candidate ranking or test result is used.
Full-population scaling is a generating-law definition, not preprocessing for
empirical held-out validation. The runner still learns its own training scale.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

VERSION = "rand-inspired-moderate-1"
FEATURES = ("xage", "female", "coins", "educdec")
PI = np.array([.75, .25])
ALPHA = 4.0
SLOPES = np.array([[.25, .15, -.20, 0.], [-.20, 0., -.15, .20]])
DGMS = ("count_empirical_heterogeneous", "count_empirical_homogeneous_control")


def _seed(seed, split, stream):
    value = f"{VERSION}:{seed}:{split}:{stream}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:16], "big")


def population(path, expected_sha256):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("RAND source differs from its frozen fingerprint")
    frame = pd.read_csv(io.BytesIO(content))
    required = {"zper", "year", "notmdvis", *FEATURES}
    if not required <= set(frame):
        raise ValueError("Original RAND table is missing required variables")
    frame = frame.assign(_source_row=np.arange(len(frame)))
    frame = frame.sort_values(["zper", "year", "_source_row"]).drop_duplicates("zper", keep="first")
    y = pd.to_numeric(frame.notmdvis, errors="coerce").to_numpy(float)
    keep = frame.zper.notna().to_numpy() & np.isfinite(y) & (y >= 0) & (y == np.floor(y))
    frame, y = frame.loc[keep], y[keep]
    raw = frame[list(FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raw[~np.isfinite(raw)] = np.nan
    missing = np.sum(np.isnan(raw), axis=0)
    medians = np.nanmedian(raw, axis=0)
    raw = np.where(np.isnan(raw), medians[None, :], raw)
    center, scale = np.mean(raw, axis=0), np.std(raw, axis=0)
    if np.any(~np.isfinite(raw)) or np.any(scale <= 0):
        raise ValueError("Prespecified covariates are not usable in this population")
    X = np.column_stack([np.ones(len(raw)), (raw - center) / scale])
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Prespecified population design is rank deficient")
    return X, y, frame._source_row.to_numpy(int), {
        "features": list(FEATURES), "median": medians.tolist(), "center": center.tolist(),
        "scale_ddof0": scale.tolist(), "missing_counts": missing.tolist(),
        "population_size": len(y), "source_sha256": expected_sha256,
        "imputation_scope": "fixed empirical generating population; no response-based covariate screening",
    }


def calibrate(X, y):
    """Match only the marginal mean and zero fraction in a restricted DGM."""
    target_mean, target_zero = float(np.mean(y)), float(np.mean(y == 0))
    if not (target_mean > 0 and 0 < target_zero < 1):
        raise ValueError("Calibration requires a positive mean and both zero and positive counts")
    relative_means = np.exp(X[:, 1:] @ SLOPES.T)
    constants = np.mean(relative_means, axis=0)

    def intercepts(low_mean):
        high_mean = (target_mean - PI[0] * low_mean) / PI[1]
        return np.log(np.array([low_mean, high_mean]) / constants)

    def zero_difference(low_mean):
        means = relative_means * np.exp(intercepts(low_mean))[None, :]
        zeros = PI[0] * np.exp(-means[:, 0]) + PI[1] * np.exp(-np.log1p(ALPHA * means[:, 1]) / ALPHA)
        return float(np.mean(zeros) - target_zero)

    # A fixed bounded bracket is part of the design, not an outcome-based retry.
    lower, upper = .02, min(.5, .8 * target_mean)
    if upper <= lower or zero_difference(lower) * zero_difference(upper) >= 0:
        raise ValueError("Prespecified moderate calibration cannot match these marginal summaries")
    low_mean = brentq(zero_difference, lower, upper, xtol=1e-13)
    beta = np.column_stack([intercepts(low_mean), SLOPES])
    mu = np.exp(X @ beta.T)
    zero_components = np.column_stack([np.exp(-mu[:, 0]), np.exp(-np.log1p(ALPHA * mu[:, 1]) / ALPHA)])
    mean = float(np.mean(mu @ PI))
    second = PI[0] * (mu[:, 0] + mu[:, 0] ** 2)
    second += PI[1] * (mu[:, 1] + (1 + ALPHA) * mu[:, 1] ** 2)
    return beta, {
        "targets": {"mean": target_mean, "zero_fraction": target_zero},
        "implied": {"mean": mean, "zero_fraction": float(np.mean(zero_components @ PI)),
                    "variance": float(np.mean(second) - mean ** 2),
                    "component_mean": np.mean(mu, axis=0).tolist(),
                    "component_mean_range": np.column_stack([mu.min(axis=0), mu.max(axis=0)]).tolist(),
                    "positive_probability_by_component": (PI * np.mean(1 - zero_components, axis=0)).tolist()},
        "matched": ["overall mean", "overall zero fraction"],
        "not_matched": ["variance", "tail quantiles", "estimated component parameters", "selected support"],
        "intercept_calibration": "bracketed root after eliminating the overall mean constraint",
        "bracket_low_component_mean": [lower, upper],
    }


def generate_inputs(spec):
    if spec["dgm"] not in DGMS:
        raise ValueError("Unknown application-inspired DGM")
    X_population, y_population, source_rows, preprocessing = population(spec["raw_path"], spec["raw_sha256"])
    beta, calibration = calibrate(X_population, y_population)
    homogeneous = spec["dgm"] == DGMS[1]
    families = ["nb2", "nb2"] if homogeneous else ["poisson", "nb2"]
    arrays = {"feature_names": np.array(["Intercept", *FEATURES])}
    for split, size in (("train", spec["n_train"]), ("test", spec["n_test"])):
        if not isinstance(size, int) or size < 1:
            raise ValueError("Sample sizes must be positive integers")
        rng_x = np.random.default_rng(_seed(spec["data_seed"], split, "covariates"))
        indices = rng_x.integers(len(X_population), size=size)
        X = X_population[indices]
        rng_z = np.random.default_rng(_seed(spec["data_seed"], split, "labels"))
        z = rng_z.choice(2, size=size, p=PI)
        mu = np.exp(X @ beta.T)
        y = np.empty(size, dtype=np.int64)
        for k, family in enumerate(families):
            rng_y = np.random.default_rng(_seed(spec["data_seed"], split, f"response:{spec['dgm']}:{k}"))
            select = z == k
            means = mu[select, k]
            y[select] = (rng_y.poisson(means) if family == "poisson" else
                         rng_y.negative_binomial(1 / ALPHA, 1 / (1 + ALPHA * means)))
        arrays.update({f"X_{split}": X, f"y_{split}": y, f"z_{split}": z,
                       f"source_rows_{split}": source_rows[indices]})
    extras = [{"alpha": ALPHA} if family == "nb2" else {} for family in families]
    truth = {"families": families, "beta_input_scale": beta.tolist(), "pi": PI.tolist(),
             "extras_sampler_scale": extras, "links": ["log", "log"],
             "slope_support": (beta[:, 1:] != 0).tolist(), "coordinate_policy": "family_locked_input_scale"}
    return arrays, {
        "version": VERSION, "dgm": spec["dgm"], "truth": truth,
        "evaluation_role": "independent_fresh_response_simulation_not_empirical_validation",
        "preprocessing": preprocessing, "heterogeneous_calibration": calibration,
        "control_definition": ("Same means, slopes and proportions; both families NB2 with alpha=4; "
                               "not recalibrated to the empirical zero fraction") if homogeneous else None,
        "scientific_scope": "Moderate application-inspired predictive comparison; not all-coordinate coverage or a fitted-model bootstrap",
        "test_independence": "Independent empirical covariate draws and fresh labels/responses; source row indices may overlap",
    }
