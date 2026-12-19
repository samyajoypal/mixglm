#!/usr/bin/env python3
"""Training-design preflight; never changes predictors or examines responses.

Exit 2 blocks fitting when a coefficient parameterization is rank deficient.
Choosing an interpretable reduced basis and mapping generating truth into it
is a scientific preprocessing decision, not an automatic silent repair here.
Rank uses design_basis's original-order, normalized 64-eps policy; this function
reports its certificate without applying the basis or modifying the input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.revision.design_basis import (
    DEFAULT_CONSTANT_RTOL,
    DEFAULT_RANK_RTOL,
    fit_design_basis,
)


def check_design(X, feature_names, *, constant_rtol=DEFAULT_CONSTANT_RTOL,
                 rank_rtol=DEFAULT_RANK_RTOL):
    basis = fit_design_basis(X, feature_names, constant_rtol=constant_rtol, rank_rtol=rank_rtol)
    metadata = basis.to_metadata()
    X = np.asarray(X, dtype=float)
    names = list(basis.feature_names)
    spans = np.ptp(X, axis=0)
    cutoffs = np.asarray(metadata["constant_tolerance_by_column"])
    constant = spans <= cutoffs
    constant[0] = False
    # Retained for historical diagnostics only, not an alternative rank gate.
    scaled = np.ones_like(X)
    scaled[:, 1:] = (X[:, 1:] - X[0, 1:]) / np.where(
        constant[1:], 1.0, spans[1:])
    scaled[:, constant] = 0.0
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = basis.rank
    duplicate_pairs = []
    for j in range(1, X.shape[1]):
        if constant[j]:
            continue
        for k in range(j + 1, X.shape[1]):
            if not constant[k] and np.array_equal(X[:, j], X[:, k]):
                duplicate_pairs.append([names[j], names[k]])
    return {
        "status": "design_pass_only" if rank == X.shape[1] else "blocked_design",
        "n_train": len(X), "columns": X.shape[1], "rank": rank,
        "rank_tolerance": metadata["input_rank_tolerance"],
        "rank_rtol": metadata["rank_rtol"], "constant_rtol": metadata["constant_rtol"],
        "rank_policy": metadata["algorithm"],
        "basis_rank_tolerance": metadata["rank_tolerance"],
        "singular_values_normalized": metadata["input_singular_values_normalized"],
        "singular_values_range_scaled": singular.tolist(),
        "range_scaled_values_role": "Historical diagnostic only; rank uses normalized basis policy.",
        "constant_or_numerically_constant_slopes": [names[j] for j in np.flatnonzero(constant)],
        "exact_duplicate_slope_pairs": duplicate_pairs,
        "decision_uses": "training covariates only",
        "qualification": "Full rank alone certifies neither mixture identification nor information nonsingularity.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    with np.load(args.data, allow_pickle=False) as data:
        X = data["X_train"]
        names = data["feature_names"] if "feature_names" in data else [f"x{j}" for j in range(X.shape[1])]
        result = check_design(X, names)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "design_pass_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
